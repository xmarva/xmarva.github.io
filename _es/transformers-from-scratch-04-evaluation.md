---
layout: post
lang: es
permalink: /es/blog/2026/transformers-from-scratch-04-evaluation/
title: "Cómo medir la calidad de una traducción automática"
date: 2025-08-11 13:00:00
last_updated: 2026-11-02
description: "Escribimos BLEU, chrF y COMET desde cero, las comparamos con el juicio de traductores profesionales y vemos si el rival ya conocía las frases de prueba."
tags: [transformers-from-scratch, machine-translation, evaluation, bleu, comet]
categories: machine-learning
thumbnail: /assets/posts/tfs/04/es/cover.png
og_image: https://modelsofmind.com/assets/posts/tfs/04/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Transformers desde cero hasta producción</strong> · lección 4 de 10 · <a href="/teaching/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformers-from-scratch-04-bleu-chrf-comet">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformers-from-scratch/blob/main/notebooks/colab/04_evaluation.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformers-from-scratch">código en GitHub</a></p>

En WMT24, la principal competencia de traducción automática, Claude 3.5 Sonnet quedó entre los ganadores en 9 de los 11 pares de idiomas. El veredicto lo dieron personas que leyeron las traducciones.

Las métricas automáticas habían señalado a otro ganador, el mismo en todos los pares: Tower 70B, de Unbabel. Según los organizadores, la causa más probable es que Tower elegía entre sus propias traducciones candidatas con COMET, y la mitad de la clasificación automática salía de una métrica de la misma familia. El sistema había aprendido a complacer al juez.

Durante casi toda su historia, la traducción automática se evaluó con una métrica mucho más tosca. De 769 artículos publicados entre 2010 y 2020, el 98,8% daba la puntuación BLEU y el 74,3% no daba ninguna otra <sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Marie, B., Fujita, A., Rubino, R. (2021). Scientific Credibility of Machine Translation Research: A Meta-Evaluation of 769 Papers. ACL.">1</a>]</sup>.

En 2022 los organizadores de la competencia de métricas de WMT titularon su informe *Stop Using BLEU*, «dejen de usar BLEU». El motivo se ve en una sola frase de nuestro propio conjunto de prueba:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/04/es/hero-light.png" width="760" alt="Una traducción correcta frente a quince referencias correctas. opus-mt-en-ru traduce «Are you coming alone?» como «Ты идёшь одна?», y en el conjunto de prueba esa frase tiene 15 traducciones rusas, cada una en un par aparte. Comparada con ellas una por una, la misma traducción correcta obtiene un BLEU de entre 16 y 35" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/04/es/hero-dark.png" width="760" alt="Una traducción correcta frente a quince referencias correctas. opus-mt-en-ru traduce «Are you coming alone?» como «Ты идёшь одна?», y en el conjunto de prueba esa frase tiene 15 traducciones rusas, cada una en un par aparte. Comparada con ellas una por una, la misma traducción correcta obtiene un BLEU de entre 16 y 35" loading="lazy">

La traducción es correcta. También lo son las quince referencias, es decir, las traducciones humanas con las que se la compara. El ruso obliga a decidir lo que el inglés deja abierto: si se trata al otro de ты («tú») o de вы («usted»), si es hombre o mujer, si viene a pie o en vehículo. (En español también habría que elegir, por ejemplo, entre «¿vienes sola?» y «¿viene usted solo?».) Los voluntarios de Tatoeba anotaron casi todas las combinaciones.

En nuestro conjunto de prueba cada referencia forma un par aparte, así que esta misma traducción se puntúa quince veces, y las quince recibe un BLEU mediocre.

En esta lección escribiremos BLEU, chrF y COMET desde cero, compararemos cada una con su implementación de referencia y después pondremos a prueba las propias métricas. Con ellas responderemos a lo que la lección 3 dejó pendiente: si la búsqueda en haz traduce mejor que la decodificación voraz y a qué distancia de opus-mt-en-ru queda nuestro modelo, entrenado en veinte minutos.

Por el camino descubriremos que el rival, opus-mt-en-ru, ya había visto una cuarta parte del examen, y comprobaremos si eso le ayudó.

**Qué vamos a hacer**

1. Reproducir una puntuación publicada de opus-mt-en-ru y ver por qué tantas cifras de los artículos no se pueden comparar entre sí.
2. Escribir BLEU y chrF, y ver cuánto cambian sus resultados con la tokenización, la letra ё y el número de referencias.
3. Desmontar COMET: escribir su pasada hacia adelante a partir del checkpoint y cotejarla con el paquete oficial.
4. Comparar las métricas con el juicio de traductores profesionales y ponerlas a prueba con traducciones estropeadas adrede.
5. Comparar nuestro modelo con opus-mt-en-ru, con intervalos de confianza, buscar los pares de prueba que opus-mt vio en su entrenamiento
   y mirar dónde falla cada modelo.

**Qué hace falta**: una GPU. En Kaggle, *Settings → Accelerator → GPU*; en Colab, *Runtime → Change runtime type → T4 GPU*.

El notebook descarga los datos y el tokenizador de la lección 1, el modelo de la lección 3, opus-mt-en-ru y el checkpoint de COMET (2,3 GB). En una T4 termina en unos veinte minutos.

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
import json
import math
import os
import re
import time
import unicodedata
import urllib.request
import zipfile
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file
from tfs import decoding
from tfs.model import Transformer
from tfs.viz import heatmap
from tokenizers import Tokenizer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# sacreBLEU, the reference implementation of BLEU and chrF
if importlib.util.find_spec("sacrebleu") is None:
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    subprocess.check_call(pip + ["sacrebleu==2.6.0"])
import sacrebleu

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you evaluate in full
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda" or SMOKE, "This lesson runs large models: switch to a GPU."
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

Cargamos del Hub de Hugging Face el conjunto de prueba de la lección 1:

```python
path = hf_hub_download("xmarva/tfs-tatoeba-en-ru", "data/test.parquet", repo_type="dataset")
test = pd.read_parquet(path)

HERO = "Are you coming alone?"
if SMOKE:  # 150 English sentences with all their translations, and the one from the picture
    chosen = set(test.en.drop_duplicates().sample(150, random_state=SEED)) | {HERO}
    test = test[test.en.isin(chosen)].reset_index(drop=True)
print("test pairs:", len(test), "distinct English sentences:", test.en.nunique())
```

<pre class="tfs-printed" markdown="0"><code>test pairs: 36385 distinct English sentences: 29243</code></pre>

## 1. Una puntuación sacada de la ficha del modelo
{: id="1-a-score-from-a-model-card"}

opus-mt-en-ru, el traductor con el que comparamos el nuestro en la lección 3, cierra su ficha en el Hub con una tabla de puntuaciones. La leemos directamente de allí:

```python
card = hf_hub_download("Helsinki-NLP/opus-mt-en-ru", "README.md")
rows = []
with open(card, encoding="utf-8") as f:
    for line in f:
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) == 3 and cells[1].replace(".", "").isdigit():  # a row of scores
            scores_here = {"BLEU": float(cells[1]), "chrF": float(cells[2])}
            rows.append({"test set": cells[0], **scores_here})
table(pd.DataFrame(rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">test set</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">newstest2012.en.ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31.100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.581</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">newstest2013.en.ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">23.500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.513</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">newstest2015-enru.en.ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27.500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.564</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">newstest2016-enru.en.ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26.400</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.548</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">newstest2017-enru.en.ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">29.100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.572</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">newstest2018-enru.en.ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25.400</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.554</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">newstest2019-enru.en.ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27.100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.533</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tatoeba.en.ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48.400</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.669</td></tr></tbody></table></div>

Dos métricas y ocho conjuntos de prueba. La última fila es la que más se acerca a nuestros datos, pero ese conjunto no es el nuestro.

La ficha se escribió en febrero de 2020, antes de que el Tatoeba Translation Challenge <sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Tiedemann, J. (2020). The Tatoeba Translation Challenge – Realistic Data Sets for Low Resource and Multilingual MT. WMT.">2</a>]</sup> publicara el conjunto de prueba que usamos. Lo que en ella se llama *Tatoeba* es una muestra de 5000 pares que la receta de entrenamiento del modelo apartó del corpus Tatoeba.

El equipo de OPUS-MT mantiene una tabla de clasificación en la que vuelve a evaluar los modelos antiguos con conjuntos de prueba nuevos. Estos son los resultados del mismo modelo en tres versiones del conjunto inglés-ruso del Tatoeba Challenge:

```python
LEADERBOARD = (
    "https://raw.githubusercontent.com/Helsinki-NLP/OPUS-MT-leaderboard/"
    "dcc11795b3653d36865af674ffa784808d721a12/models/OPUS-MT-models/en-ru/"
)
scores_file = urllib.request.urlopen(LEADERBOARD + "opus-2020-02-11.scores.txt")
rows = []
for line in scores_file.read().decode().splitlines():
    pair, test_set, chrf, bleu, release, sentences, words = line.split("\t")
    if test_set.startswith("tatoeba"):
        scores_here = {"BLEU": float(bleu), "chrF": float(chrf)}
        rows.append({"test set": test_set, "sentences": int(sentences), **scores_here})
published = pd.DataFrame(rows)
table(published, digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">test set</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">sentences</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">tatoeba-test-v2020-07-28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48.800</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.671</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">tatoeba-test-v2021-03-30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15,118</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">47.600</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.667</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">tatoeba-test-v2021-08-07</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19,425</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">46.800</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.661</td></tr></tbody></table></div>

El mismo modelo, los mismos pesos y tres cifras, todas con el nombre de Tatoeba. El conjunto creció con cada versión. La nuestra, v2023-09-26, es la más reciente y contiene entera la v2021-08-07. Para comprobarlo, descargamos esa versión, la normalizamos como hicimos con la nuestra en la lección 1 y buscamos cada uno de sus pares en nuestro conjunto de prueba.

La normalización es la de la lección 1, sin cambios: Unicode NFKC, sin marcas de acento, comillas rectas, un solo tipo de raya y un espacio entre palabras.

```python
QUOTES = {"«": '"', "»": '"', "„": '"', "“": '"', "”": '"', "‘": "'", "’": "'", "–": "—"}


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    kept = [char for char in text if unicodedata.category(char) != "Mn"]  # no stress marks
    text = "".join(kept)
    for fancy, plain in QUOTES.items():
        text = text.replace(fancy, plain)
    text = re.sub(r"\s+-\s+", " — ", text)  # " - " is a dash
    text = re.sub(r"\s+", " ", text)
    return text.strip()
```

```python
TESTSETS = (
    "https://raw.githubusercontent.com/Helsinki-NLP/OPUS-MT-testsets/"
    "ac0f19c0be3cb4e0d9450fcb2d7a9847c4bdd180/testsets/eng-rus/"
)
v2021_en = urllib.request.urlopen(TESTSETS + "tatoeba-test-v2021-08-07.eng").read().decode()
v2021_ru = urllib.request.urlopen(TESTSETS + "tatoeba-test-v2021-08-07.rus").read().decode()
v2021 = pd.DataFrame({"en": v2021_en.splitlines(), "ru": v2021_ru.splitlines()})

our_pairs = set(zip(test.en, test.ru))
found = 0
for en, ru in zip(v2021.en, v2021.ru):
    if (normalize(en), normalize(ru)) in our_pairs:
        found += 1
print("v2021-08-07 pairs:", len(v2021), "of them in our test set:", found)
```

<pre class="tfs-printed" markdown="0"><code>v2021-08-07 pairs: 19425 of them in our test set: 19425</code></pre>

Están todos, así que podemos reproducir por nuestra cuenta la cifra de la tabla, que es lo primero que conviene hacer con cualquier métrica antes de fiarse de ella. Traducimos esas frases con opus-mt-en-ru tal como está publicado en el Hub y las puntuamos con sacreBLEU, la implementación estándar de BLEU y chrF.

Mantenemos la decodificación que opus-mt-en-ru trae configurada, la búsqueda con un haz de cuatro que vimos en la lección 3. Ordenamos las frases por longitud, para que en cada lote queden juntas las de tamaño parecido y haga falta poco relleno. Además, guardamos las traducciones en una caché, porque la misma frase inglesa aparece en varios pares y no hay que traducirla dos veces.

```python
opus_tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-ru")
opus = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-ru").to(device).eval()
opus_cache = {}


@torch.no_grad()
def translate_opus(sentences, batch_size=64):
    todo = [s for s in dict.fromkeys(sentences) if s not in opus_cache]
    todo.sort(key=len)  # similar lengths in one batch: little padding
    for start in range(0, len(todo), batch_size):
        chunk = todo[start : start + batch_size]
        batch = opus_tokenizer(chunk, return_tensors="pt", padding=True).to(device)
        output = opus.generate(**batch)  # its generation_config: 4 beams
        texts = opus_tokenizer.batch_decode(output, skip_special_tokens=True)
        for sentence, text in zip(chunk, texts):
            opus_cache[sentence] = text
    return [opus_cache[s] for s in sentences]
```

```python
if SMOKE:
    v2021 = v2021.head(200)

start = time.perf_counter()
v2021_hyps = translate_opus(list(v2021.en))
print("translated", len(v2021), "sentences in", round(time.perf_counter() - start), "s")

bleu = sacrebleu.BLEU()
our_bleu = bleu.corpus_score(v2021_hyps, [list(v2021.ru)])
our_chrf = sacrebleu.corpus_chrf(v2021_hyps, [list(v2021.ru)])
row = published[published["test set"] == "tatoeba-test-v2021-08-07"].iloc[0]
print("leaderboard:  BLEU", row.BLEU, " chrF", row.chrF)
our_chrf_share = round(our_chrf.score / 100, 4)  # the leaderboard writes chrF from 0 to 1
print("we measure:   BLEU", round(our_bleu.score, 1), " chrF", our_chrf_share)
print("signature:   ", bleu.get_signature())
```

<pre class="tfs-printed" markdown="0"><code>translated 19425 sentences in 128 s
leaderboard:  BLEU 46.8  chrF 0.66066
we measure:   BLEU 46.8  chrF 0.6608
signature:    nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0</code></pre>

BLEU coincide con la tabla hasta el decimal, y chrF difiere en una cantidad mínima. El conjunto de prueba, los pesos y la métrica son los mismos, y también la configuración, que está anotada en la última línea, la firma. Por eso salen los mismos números.

Basta con cambiar una de esas cuatro cosas para que dejen de coincidir. El 48,4 de la ficha y los números de la tabla describen los mismos pesos en conjuntos de prueba distintos, y nada en la ficha avisa de que ese Tatoeba no es el que usan los demás.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

Una puntuación solo se puede comparar con otras del mismo conjunto de prueba, con las mismas referencias y con la misma configuración de la métrica.
</div>

## 2. El plan
{: id="2-the-plan"}

Ahora, lo principal: comparar nuestro modelo con opus-mt-en-ru en todo nuestro conjunto de prueba.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/04/es/plan-light.png" width="760" alt="El plan de la lección. Los 36 385 pares de prueba los traducen tres sistemas: nuestro modelo con decodificación voraz, nuestro modelo con búsqueda en haz y opus-mt-en-ru. BLEU, chrF y COMET puntúan las traducciones frente a las referencias; después se examinan las propias métricas, con el juicio de traductores profesionales y con traducciones estropeadas adrede, y el bootstrap pone intervalos de confianza a las diferencias entre los sistemas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/04/es/plan-dark.png" width="760" alt="El plan de la lección. Los 36 385 pares de prueba los traducen tres sistemas: nuestro modelo con decodificación voraz, nuestro modelo con búsqueda en haz y opus-mt-en-ru. BLEU, chrF y COMET puntúan las traducciones frente a las referencias; después se examinan las propias métricas, con el juicio de traductores profesionales y con traducciones estropeadas adrede, y el bootstrap pone intervalos de confianza a las diferencias entre los sistemas" loading="lazy">

Hay tres traductores y tres métricas. BLEU cuenta las palabras que la traducción comparte con la referencia, chrF cuenta los caracteres, y COMET es una red neuronal entrenada para predecir la nota que pondría una persona. En la segunda mitad de la lección se examinan las propias métricas.

## 3. Traducimos el conjunto de prueba
{: id="3-translating-the-test-set"}

Nuestro modelo y su tokenizador vienen del Hub, donde los dejamos publicados en las lecciones 3 y 1:

```python
tokenizer_path = hf_hub_download("xmarva/tfs-bpe-en-ru-16k", "tokenizer.json")
tokenizer = Tokenizer.from_file(tokenizer_path)
MODEL_REPO = "xmarva/tfs-transformer-en-ru"
with open(hf_hub_download(MODEL_REPO, "config.json")) as f:
    CONFIG = json.load(f)
model = Transformer(**CONFIG)
model.load_state_dict(load_file(hf_hub_download(MODEL_REPO, "model.safetensors")))
model = model.to(device).eval()
print(sum(p.numel() for p in model.parameters()), "parameters")
```

<pre class="tfs-printed" markdown="0"><code>9625600 parameters</code></pre>

La búsqueda en haz de la lección 3 traducía las frases de una en una, y con el conjunto entero tardaría buena parte de una hora.

El módulo `tfs.decoding` del curso contiene los mismos dos procedimientos, la decodificación voraz y la búsqueda en haz, iguales paso por paso salvo en una cosa: los haces de muchas frases pasan juntos por el decodificador. Agrupar las frases no debe alterar ni una sola traducción. Lo comprobamos con las frases de la lección 3, traducidas primero una a una y luego todas a la vez:

```python
PROBES = [
    "The researcher said she was exhausted.",
    "The teacher said she was tired.",
    "My neighbour said he was busy.",
    "Tom forgot to lock the door.",
    "I can't believe you did that.",
    HERO,
]
alone = []
for sentence in PROBES:
    alone.append(decoding.beam_search(model, tokenizer, [sentence])[0])
together = decoding.beam_search(model, tokenizer, PROBES)
assert together == alone
table(pd.DataFrame({"English": PROBES, "ours, beam of 4": together}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ours, beam of 4</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The researcher said she was exhausted.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователи сказали, что она измотанная.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The teacher said she was tired.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Учитель сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">My neighbour said he was busy.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой сосед сказал, что занят.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom forgot to lock the door.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том забыл запереть дверь.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I can&#x27;t believe you did that.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Поверить не могу, что ты это сделал.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Are you coming alone?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты придёшь один?</td></tr></tbody></table></div>

Ahora traducimos todas las frases inglesas distintas del conjunto de prueba. Cada traductor ve cada frase una sola vez, por muchas referencias que tenga.

```python
sentences = list(dict.fromkeys(test.en))

start = time.perf_counter()
greedy = decoding.greedy(model, tokenizer, sentences)
print("ours, greedy:", round(time.perf_counter() - start), "s")

start = time.perf_counter()
beam = decoding.beam_search(model, tokenizer, sentences)
print("ours, beam of 4:", round(time.perf_counter() - start), "s")

start = time.perf_counter()
opus_raw = translate_opus(sentences)
print("opus-mt-en-ru:", round(time.perf_counter() - start), "s")
print(len(sentences), "sentences each")
```

<pre class="tfs-printed" markdown="0"><code>ours, greedy: 41 s
ours, beam of 4: 72 s
opus-mt-en-ru: 120 s
29243 sentences each</code></pre>

Falta un paso antes de puntuar. En la lección 1 normalizamos nuestras referencias, que quedaron con un solo tipo de raya y con comillas rectas en lugar de las angulares, que los rusos llaman «ёлочки», «abetitos».

Nuestro modelo aprendió de textos normalizados y escribe igual. opus-mt-en-ru aprendió de textos en bruto y pone comillas angulares, que una métrica contaría como caracteres equivocados al compararlas con nuestras referencias. Para que la comparación sea justa, todas las traducciones pasan por la misma normalización que las referencias:

```python
opus_normalized = [normalize(text) for text in opus_raw]
changed = []
for raw, clean in zip(opus_raw, opus_normalized):
    if raw != clean:
        changed.append({"opus-mt-en-ru writes": raw, "normalized": clean})
print("translations changed by the normalization:", len(changed))
table(pd.DataFrame(changed).head(4))
```

<pre class="tfs-printed" markdown="0"><code>translations changed by the normalization: 918</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">opus-mt-en-ru writes</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">normalized</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2013 год - это год, который я никогда не забуду.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2013 год — это год, который я никогда не забуду.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2013 год - это год, который я никогда не забуду.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2013 год — это год, который я никогда не забуду.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Пчела - это не птица.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Пчела — это не птица.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">По словам Юджина Вигнера, лауреата Нобелевской премии в области физики, сознательное осознание людьми может действительно «проникать» — каким-то необъяснимым образом — и изменить физическое состояние системы.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">По словам Юджина Вигнера, лауреата Нобелевской премии в области физики, сознательное осознание людьми может действительно &quot;проникать&quot; — каким-то необъяснимым образом — и изменить физическое состояние системы.</td></tr></tbody></table></div>

```python
SYSTEMS = ["ours, greedy", "ours, beam", "opus-mt-en-ru"]
outputs = {
    "ours, greedy": dict(zip(sentences, greedy)),
    "ours, beam": dict(zip(sentences, beam)),
    "opus-mt-en-ru": dict(zip(sentences, opus_normalized)),
}
for system in SYSTEMS:
    test[system] = test.en.map(outputs[system])  # a translation for every test pair
table(test.sample(6, random_state=SEED)[["en", "ru", *SYSTEMS]])
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">en</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ru</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ours, greedy</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ours, beam</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">opus-mt-en-ru</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The novel has been translated into German.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Роман переведён на немецкий язык.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Роман был переведён на немецкий роман.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Роман был переведён на немецкий роман.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Роман был переведен на немецкий язык.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I wonder why you never told me about it.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Интересно, почему ты никогда мне об этом не рассказывал.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Интересно, почему ты никогда мне об этом не рассказывал.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Интересно, почему ты никогда мне об этом не рассказывал.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Интересно, почему ты никогда не говорил мне об этом.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Arguing is no way to go about it.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Спорить здесь не вариант.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">И продолжаться не сподвигается.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Спасание — не способа пойти об этом.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Спорить — это не способ.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Please tell me I&#x27;m right.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Скажи мне, пожалуйста, что я прав.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Пожалуйста, скажи мне, что я прав.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Пожалуйста, скажи мне, что я прав.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Пожалуйста, скажи мне, что я прав.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I watch TV all the time.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я всё время смотрю телевизор.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я постоянно смотрю телевизор.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я постоянно смотрю телевизор.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я все время смотрю телевизор.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tell Tom that I may be late.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Скажи Тому, что я могу опоздать.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Скажи Тому, что я, возможно, опоздаю.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Скажи Тому, что я, возможно, опоздаю.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Скажи Тому, что я, возможно, опоздаю.</td></tr></tbody></table></div>

## 4. BLEU
{: id="4-bleu"}

**BLEU**<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Papineni, K., Roukos, S., Ward, T., Zhu, W.-J. (2002). BLEU: a Method for Automatic Evaluation of Machine Translation. ACL.">3</a>]</sup> hace una pregunta muy simple: ¿cuántas de las secuencias de palabras de la traducción están también en la referencia? Cuenta **n-gramas**, grupos de n palabras seguidas, con n de 1 a 4. Las palabras sueltas que coinciden premian el vocabulario acertado; los grupos de cuatro premian también el orden.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/04/es/bleu-ngrams-light.png" width="760" alt="Un sinónimo rompe n-gramas de todas las longitudes. Nuestro modelo traduce «Tell Tom that I may be late.» como «Скажи Тому, что я, возможно, опоздаю.», y la referencia dice «может быть» en lugar de «возможно». Coinciden 9 de las 10 palabras sueltas, pero solo 3 de los 7 grupos de cuatro, y con la penalización por brevedad una traducción correcta se queda en un BLEU de 60" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/04/es/bleu-ngrams-dark.png" width="760" alt="Un sinónimo rompe n-gramas de todas las longitudes. Nuestro modelo traduce «Tell Tom that I may be late.» como «Скажи Тому, что я, возможно, опоздаю.», y la referencia dice «может быть» en lugar de «возможно». Coinciden 9 de las 10 palabras sueltas, pero solo 3 de los 7 grupos de cuatro, y con la penalización por brevedad una traducción correcta se queda en un BLEU de 60" loading="lazy">

Dos detalles impiden hacer trampa. El primero es el **recorte** (clipping): una palabra repetida en la traducción cuenta, como mucho, tantas veces como aparece en la referencia. Por eso no sirve de nada escribir «Том» diez veces.

El segundo hace falta porque la precisión, es decir, la proporción de aciertos, premiaría por sí sola una traducción que se limitara a lo seguro: de «Том.», por ejemplo, todas las palabras están en la referencia. De ahí la **penalización por brevedad**, un factor que baja la puntuación cuando las traducciones son más cortas que las referencias.

$$p_n = \frac{\sum_{s} \sum_{g \in G_n(h_s)} \min\big(c_{h_s}(g),\, c_{r_s}(g)\big)}{\sum_{s} \sum_{g \in
G_n(h_s)} c_{h_s}(g)}, \qquad \mathrm{BP} = \begin{cases} 1 & c > r \\ e^{\,1 - r/c} & c \le r \end{cases},
\qquad \mathrm{BLEU} = \mathrm{BP} \cdot \exp\Big(\frac{1}{4} \sum_{n=1}^{4} \log p_n\Big).$$

$$G_n(h_s)$$ es el conjunto de n-gramas distintos de la traducción $$h_s$$ de la frase de prueba $$s$$. $$c_{h_s}(g)$$ dice cuántas veces aparece el n-grama $$g$$ en la traducción y $$c_{r_s}(g)$$ cuántas en la referencia, de modo que el mínimo es el recorte. $$p_n$$ es la proporción de n-gramas de la traducción que la referencia confirma, y las dos sumas recorren todo el conjunto de prueba antes de dividirse.

$$c$$ y $$r$$ son las longitudes totales, en palabras, de todas las traducciones y de todas las referencias. Las cuatro precisiones se combinan con una media geométrica, que no perdona: un cero en cualquier $$n$$ deja en cero la puntuación entera. El BLEU que se publica es este número multiplicado por 100.

Fíjese en que BLEU es una propiedad de un conjunto de prueba entero. Papineni y sus colegas escriben que «solo tiene que coincidir con el juicio humano en el promedio de un corpus de prueba; en frases sueltas, la puntuación se apartará a menudo de lo que diría una persona». La imagen de arriba, con una sola frase, sirve para entender el cálculo, pero no para juzgar un sistema.

Empecemos por separar las palabras. En «забыл,» ¿dónde acaba el verbo y dónde empieza la coma? El tokenizador que sacreBLEU trae por defecto, llamado **13a**, separa de las palabras los signos de puntuación. Usamos el mismo, para que nuestro BLEU y el de sacreBLEU vean las mismas palabras y se puedan comparar con exactitud:

```python
from sacrebleu.tokenizers.tokenizer_13a import Tokenizer13a

tokenize_13a = Tokenizer13a()
print(tokenize_13a("Том забыл, чтобы я забыл дверь.").split())
```

<pre class="tfs-printed" markdown="0"><code>[&#x27;Том&#x27;, &#x27;забыл&#x27;, &#x27;,&#x27;, &#x27;чтобы&#x27;, &#x27;я&#x27;, &#x27;забыл&#x27;, &#x27;дверь&#x27;, &#x27;.&#x27;]</code></pre>

Después viene el recuento. `bleu_stats` devuelve todo lo que BLEU necesita de una frase: cuántos n-gramas coinciden y cuántos hay para cada $$n$$, más las dos longitudes. Ya admite varias referencias, que harán falta en la sección 6. En ese caso cada n-grama cuenta, como mucho, tantas veces como aparece en la referencia que más lo repite, y como longitud de referencia se toma la más cercana a la de la traducción.

```python
def ngram_counts(items, n):
    counts = Counter()
    for i in range(len(items) - n + 1):
        counts[tuple(items[i : i + n])] += 1
    return counts


def bleu_stats(hypothesis, references, max_n=4):
    words = tokenize_13a(hypothesis).split()
    reference_words = [tokenize_13a(r).split() for r in references]
    matched, total = [], []
    for n in range(1, max_n + 1):
        most = Counter()  # the largest count of each n-gram in any one reference
        for ref in reference_words:
            for gram, count in ngram_counts(ref, n).items():
                most[gram] = max(most[gram], count)
        clipped = 0
        for gram, count in ngram_counts(words, n).items():
            clipped += min(count, most[gram])
        matched.append(clipped)
        total.append(max(len(words) - n + 1, 0))
    lengths = [len(ref) for ref in reference_words]
    # the closest reference length; on a tie, the shorter one
    closest = min(lengths, key=lambda length: (abs(length - len(words)), length))
    return matched + total + [len(words), closest]
```

Y la fórmula, aplicada a las sumas de un conjunto de prueba:

```python
def bleu_from_stats(stats, max_n=4):
    stats = np.asarray(stats, dtype=float)
    if stats.ndim == 2:
        stats = stats.sum(axis=0)  # one row per sentence: sum over the test set
    matched, total = stats[:max_n], stats[max_n : 2 * max_n]
    c, r = stats[2 * max_n], stats[2 * max_n + 1]
    if matched.min() == 0:
        return 0.0
    log_precision = np.log(matched / total).mean()
    brevity = 1.0 if c > r else math.exp(1 - r / c)
    return 100 * brevity * math.exp(log_precision)
```

Probamos con un conjunto de tres frases, tan pequeño que se puede revisar a mano. La primera la escribió nuestro modelo en la lección 3, tras dos épocas de entrenamiento; su segundo «забыл» se recorta.

La segunda se diferencia de su referencia en una letra. La tercera es la de la imagen.

```python
tiny = [
    ("Том забыл, чтобы я забыл дверь.", "Том забыл запереть дверь."),
    ("Ты еще слишком молода.", "Ты ещё слишком молода."),
    ("Скажи Тому, что я, возможно, опоздаю.", "Скажи Тому, что я, может быть, опоздаю."),
]
tiny_stats = []
for hypothesis, reference in tiny:
    stats = bleu_stats(hypothesis, [reference])
    tiny_stats.append(stats)
    print(hypothesis, "| matched", stats[:4], "of", stats[4:8], "| lengths", stats[8:])

ours = bleu_from_stats(tiny_stats)
theirs = sacrebleu.corpus_bleu([h for h, _ in tiny], [[r for _, r in tiny]]).score
assert abs(ours - theirs) < 1e-9
print("BLEU of the three:", round(ours, 2), "= sacreBLEU's", round(theirs, 2))
```

<pre class="tfs-printed" markdown="0"><code>Том забыл, чтобы я забыл дверь. | matched [4, 2, 0, 0] of [8, 7, 6, 5] | lengths [8, 5]
Ты еще слишком молода. | matched [4, 2, 1, 0] of [5, 4, 3, 2] | lengths [5, 5]
Скажи Тому, что я, возможно, опоздаю. | matched [9, 7, 5, 3] of [10, 9, 8, 7] | lengths [10, 11]
BLEU of the three: 41.87 = sacreBLEU&#x27;s 41.87</code></pre>

El «забыл» repetido cuenta una sola vez. La ё que falta le cuesta a la segunda frase una palabra entera y todos los n-gramas que la contienen, y a la tercera le pasa lo mismo con el sinónimo. Dos de las tres traducciones son correctas, y aun así el conjunto no pasa de la puntuación de arriba.

Ahora, el conjunto de prueba de verdad. Las estadísticas de cada frase se calculan una vez y se guardan, porque en la sección 10 las volveremos a muestrear mil veces.

```python
bleu_rows = {}
scores = []
for system in SYSTEMS:
    stats = []
    for hypothesis, reference in zip(test[system], test.ru):
        stats.append(bleu_stats(hypothesis, [reference]))
    bleu_rows[system] = np.array(stats)
    ours = bleu_from_stats(bleu_rows[system])
    theirs = sacrebleu.corpus_bleu(list(test[system]), [list(test.ru)]).score
    assert abs(ours - theirs) < 1e-6
    scores.append({"system": system, "BLEU": ours})
table(pd.DataFrame(scores), digits=1)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">system</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ours, greedy</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">39.6</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ours, beam</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40.8</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">45.4</td></tr></tbody></table></div>

Nuestras funciones y sacreBLEU coinciden hasta la última cifra en los tres sistemas.

<p class="takeaway" markdown="1">opus-mt-en-ru va en cabeza con un BLEU de 45,4; nuestro modelo, con búsqueda en haz, llega a 40,8, alrededor de un punto más que con la decodificación voraz, que se queda en 39,6.</p>

Si un punto es mucho o poco, lo veremos en la sección 10. Antes conviene saber de cuántas maneras cambian estos números aunque las traducciones sean exactamente las mismas.

¿Cuánto pierde cada sistema por la brevedad? Situamos su cociente $$c/r$$ de longitudes totales sobre la curva de la penalización:

```python
ratios = np.linspace(0.9, 1.06, 200)  # around 1, where the three systems are
penalty = np.where(ratios > 1, 1.0, np.exp(1 - 1 / ratios))

fig, ax = plt.subplots(figsize=(6.4, 3))
ax.plot(ratios, penalty, color=COLORS["muted"])
for system, color in zip(SYSTEMS, [COLORS["enc"], COLORS["dec"], COLORS["data"]]):
    totals = bleu_rows[system].sum(axis=0)
    ratio = totals[8] / totals[9]  # translation words / reference words
    brevity = 1.0 if ratio > 1 else math.exp(1 - 1 / ratio)
    ax.plot(ratio, brevity, "o", color=color, label=f"{system}: c/r = {ratio:.3f}")
ax.set_xlabel("c / r, total length of the translations over the references")
ax.set_ylabel("brevity penalty")
ax.set_title("The brevity penalty")
ax.legend(fontsize=9)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/04/es/output-01.png" alt="La penalización por brevedad de los tres sistemas. La curva sube con c/r, la longitud total de las traducciones dividida por la de las referencias, hasta llegar a 1, y ahí se queda plana. Nuestro modelo con decodificación voraz (1,004) cae en la parte plana; opus-mt-en-ru (0,992) y nuestro modelo con búsqueda en haz (0,979), en la pendiente" loading="lazy">

La decodificación voraz escribe algo más que las referencias y no recibe penalización. La búsqueda en haz se queda corta y sí la recibe. La lección 3 ya avisaba de que prefiere las traducciones breves, y su propia penalización por longitud lo corrige solo en parte, así que algo de lo que gana en precisión lo pierde en brevedad. opus-mt-en-ru también usa búsqueda en haz y también pierde algo, aunque menos.

### Por qué un BLEU necesita firma
{: id="tokenization-and-why-a-bleu-score-needs-a-signature"}

El tokenizador 13a desciende de `mteval-v13a.pl`, el script de Perl con el que WMT puntuó durante años. Sus reglas separan los signos de puntuación ASCII y nada más; un comentario en el código de sacreBLEU dice que se escribió «suponiendo lenguas occidentales».

Las «ёлочки» rusas y los puntos suspensivos «…» se quedan pegados a la palabra, y a una pregunta en español le pasaría lo mismo con el «¿». El tokenizador `intl` separa todos los signos de puntuación de Unicode. Compárelos en una traducción de opus-mt-en-ru todavía sin normalizar:

```python
glued = None
for text in opus_raw:
    if "«" in text and len(text) < 60:
        glued = text
        break
if glued is None:  # the smoke slice may have no such sentence
    glued = "Он сказал: «Я не знаю…»"

tokenize_intl = sacrebleu.BLEU(tokenize="intl").tokenizer
rows = [tokenize_13a(glued).split(), tokenize_intl(glued).split()]
token_chips(rows, labels=["13a", "intl"], mark_spaces=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/04/output-02.png" alt="La misma frase en dos tokenizadores. Con 13a las comillas angulares siguen pegadas a «Я» y a «тебя»; con intl cada una es un token aparte" loading="lazy">

Si cambian las palabras, cambian los n-gramas y cambia el BLEU. Aquí está el de los mismos tres sistemas, con las mismas traducciones y las mismas referencias, según cuatro tokenizadores de sacreBLEU, con mayúsculas y con todo en minúsculas:

```python
rows = []
for tokenize in ["13a", "intl", "char", "none"]:
    for lowercase in [False, True]:
        metric = sacrebleu.BLEU(tokenize=tokenize, lowercase=lowercase)
        row = {"tokenizer": tokenize, "lowercase": lowercase}
        for system in SYSTEMS:
            row[system] = metric.corpus_score(list(test[system]), [list(test.ru)]).score
        rows.append(row)
table(pd.DataFrame(rows), digits=1)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">tokenizer</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">lowercase</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ours, greedy</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ours, beam</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">opus-mt-en-ru</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">13a</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">False</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">39.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40.8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">45.4</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">13a</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">46.2</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">intl</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">False</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">39.8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">45.6</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">intl</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41.8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">46.4</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">char</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">False</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">63.8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">70.2</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">char</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64.8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">70.8</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">none</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">False</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">33.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">39.1</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">none</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">39.8</td></tr></tbody></table></div>

Sin tokenizar (`none`), «забыл,» y «забыл» son palabras distintas, y todas las puntuaciones bajan varios puntos. Si cada carácter cuenta como una palabra (`char`), se inflan en más de veinte.

Pasarlo todo a minúsculas suma un poco. Cambiar `13a` por `intl` suma menos en nuestro texto normalizado, porque en la lección 1 ya convertimos las «ёлочки» en comillas rectas, que 13a sí separa. El orden de los tres sistemas no cambia nunca. Los números sí cambian, y más que la diferencia entre la búsqueda en haz y la decodificación voraz.

Por eso [Post (2018)](https://aclanthology.org/W18-6319/) escribió sacreBLEU y pidió que toda puntuación se publicara con su **firma**. Entre configuraciones de uso corriente, y con las mismas traducciones, midió diferencias de hasta 1,8 puntos de BLEU, y de 1,3 en inglés-ruso. Una puntuación sin firma no se puede comparar con nada:

```python
metric = sacrebleu.BLEU()
metric.corpus_score(list(test["ours, beam"]), [list(test.ru)])  # a signature needs a score
print(metric.get_signature())
```

<pre class="tfs-printed" markdown="0"><code>nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0</code></pre>

`nrefs:1`, una referencia por frase. `case:mixed`, las mayúsculas cuentan. `eff:no`, sin el truco del «orden efectivo» para las frases demasiado cortas para tener 4-gramas.

`tok:13a`, el tokenizador. `smooth:exp`, qué se hace cuando una cuenta da cero. `version`, la versión del paquete, porque las implementaciones también cambian.

Pero la comparación falla, incluso con firma, si los textos difieren. Nuestras referencias se normalizaron en la lección 1, y por eso normalizamos también lo que escribe opus-mt-en-ru. Sin ese paso su puntuación baja, y solo por la forma de las comillas y las rayas:

```python
raw_by_pair = test.en.map(dict(zip(sentences, opus_raw)))
raw_bleu = sacrebleu.corpus_bleu(list(raw_by_pair), [list(test.ru)]).score
print("opus-mt-en-ru, raw:       ", round(raw_bleu, 2))
print("opus-mt-en-ru, normalized:", round(bleu_from_stats(bleu_rows["opus-mt-en-ru"]), 2))
```

<pre class="tfs-printed" markdown="0"><code>opus-mt-en-ru, raw:        44.47
opus-mt-en-ru, normalized: 45.39</code></pre>

### La letra ё
{: id="the-letter-ё"}

En los libros y periódicos rusos la ё suele imprimirse como е: «все» por «всё», «еще» por «ещё». Las dos grafías son correctas, y la ё solo es obligatoria donde la palabra quedaría ambigua.

Los voluntarios de Tatoeba, en cambio, la escriben a menudo. Contemos con qué frecuencia lo hacen ellos y con qué frecuencia los traductores:

```python
def has_yo(text):
    return "ё" in text or "Ё" in text


def without_yo(text):
    return text.replace("ё", "е").replace("Ё", "Е")


print(f"references with ё: {test.ru.map(has_yo).mean():.1%}")
rows = []
for system in SYSTEMS:
    plain = [without_yo(text) for text in test[system]]
    references = [without_yo(text) for text in test.ru]
    rows.append(
        {
            "system": system,
            "writes ё": f"{test[system].map(has_yo).mean():.1%}",
            "BLEU": bleu_from_stats(bleu_rows[system]),
            "BLEU, ё as е": sacrebleu.corpus_bleu(plain, [references]).score,
        }
    )
table(pd.DataFrame(rows), digits=3)
```

<pre class="tfs-printed" markdown="0"><code>references with ё: 12.5%</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">system</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">writes ё</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU, ё as е</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ours, greedy</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">13.3%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">39.648</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">39.864</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ours, beam</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">13.0%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40.840</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41.053</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3.8%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">45.386</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">46.799</td></tr></tbody></table></div>

Nuestro modelo aprendió de Tatoeba y escribe la ё más o menos con la misma frecuencia que las referencias. opus-mt-en-ru aprendió de todo OPUS y la mayoría de las veces prescinde de ella.

Si se igualan ё y е, opus-mt-en-ru gana más de un punto de BLEU y nuestro modelo, casi nada. La tipografía jugaba a nuestro favor y ocultaba la ventaja real de opus-mt-en-ru, que es mayor de lo que parecía. Basta con escribir una letra como la escribe la imprenta rusa para que BLEU la cuente como error de traducción.

## 5. chrF
{: id="5-chrf"}

El ruso forma las palabras por partes: una raíz y, detrás, los sufijos y las terminaciones de caso, número y género. En la lección 1 medimos lo que eso supone para un vocabulario.

Para BLEU, la palabra acertada en la forma equivocada vale lo mismo que una palabra ausente: «сказал» («dijo», si habla él) no es «сказала» («dijo», si habla ella), y «Тому» («a Tom») no es «Том». Una métrica para el ruso debería reconocer la parte acertada.

**chrF**<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Popović, M. (2015). chrF: character n-gram F-score for automatic MT evaluation. WMT.">4</a>]</sup> lo consigue contando caracteres en vez de palabras. Toma los n-gramas de caracteres de la traducción y de la referencia, con n de 1 a 6 y sin los espacios, y calcula cuántos tienen en común:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/04/es/chrf-word-light.png" width="760" alt="chrF reconoce la parte acertada de una palabra. Se compara «сказал» con la referencia «сказала», con n de 1 a 6. Todos los n-gramas de la traducción están en la referencia, y la precisión es 1; la referencia tiene además, para cada n, un n-grama con su última letra, y por eso la exhaustividad baja a medida que n crece. Con una precisión media de 1,00 y una exhaustividad de 0,73, chrF es 78, mientras que una métrica de palabras solo ve una palabra equivocada" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/04/es/chrf-word-dark.png" width="760" alt="chrF reconoce la parte acertada de una palabra. Se compara «сказал» con la referencia «сказала», con n de 1 a 6. Todos los n-gramas de la traducción están en la referencia, y la precisión es 1; la referencia tiene además, para cada n, un n-grama con su última letra, y por eso la exhaustividad baja a medida que n crece. Con una precisión media de 1,00 y una exhaustividad de 0,73, chrF es 78, mientras que una métrica de palabras solo ve una palabra equivocada" loading="lazy">

chrF mide además algo que BLEU no mide, la **exhaustividad** (recall), es decir, qué parte de los n-gramas de la referencia reproduce la traducción. Si la traducción omite algo, la exhaustividad baja, y por eso chrF no necesita penalización por brevedad.

$$\mathrm{chrP} = \frac{1}{N} \sum_{n=1}^{N} \frac{m_n}{h_n}, \qquad \mathrm{chrR} = \frac{1}{N} \sum_{n=1}^{N}
\frac{m_n}{r_n}, \qquad \mathrm{chrF}_\beta = (1 + \beta^2)\, \frac{\mathrm{chrP} \cdot
\mathrm{chrR}}{\beta^2\, \mathrm{chrP} + \mathrm{chrR}}.$$

$$h_n$$ y $$r_n$$ son los n-gramas de caracteres que hay en las traducciones y en las referencias, y $$m_n$$ los que comparten (con recorte, como en BLEU), sumados sobre todo el conjunto de prueba. La precisión y la exhaustividad se promedian sobre $$N = 6$$ órdenes y se combinan en una medida F, en la que la exhaustividad pesa $$\beta$$ veces lo que la precisión.

sacreBLEU usa $$\beta = 2$$, el valor que mejor coincidía con los juicios humanos en el estudio de [Popović (2016)](https://aclanthology.org/W16-2341/). Un orden sin ningún n-grama, por ejemplo los 6-gramas de una respuesta de tres letras, queda fuera de los promedios.

El código sigue la fórmula. Cuando hay varias referencias, el chrF de sacreBLEU se queda, en cada frase, con la que da la mejor puntuación, y `chrf_stats` hace lo mismo:

```python
def char_ngram_counts(text, max_n):
    chars = "".join(text.split())  # spaces removed
    return [ngram_counts(chars, n) for n in range(1, max_n + 1)]


def chrf_from_stats(stats, max_n=6, beta=2):
    stats = np.asarray(stats, dtype=float)
    if stats.ndim == 2:
        stats = stats.sum(axis=0)  # one row per sentence: sum over the test set
    precisions, recalls = [], []
    for n in range(max_n):
        h, r, m = stats[3 * n : 3 * n + 3]
        if h > 0 and r > 0:  # orders without n-grams are left out
            precisions.append(m / h)
            recalls.append(m / r)
    if not precisions:
        return 0.0
    p, r = np.mean(precisions), np.mean(recalls)
    if p + r == 0:
        return 0.0
    return 100 * (1 + beta**2) * p * r / (beta**2 * p + r)
```

```python
def chrf_stats(hypothesis, references, max_n=6):
    hyp_counts = char_ngram_counts(hypothesis, max_n)
    best, best_score = None, -1.0
    for reference in references:
        ref_counts = char_ngram_counts(reference, max_n)
        stats = []
        for n in range(max_n):
            shared = 0
            for gram, count in hyp_counts[n].items():
                shared += min(count, ref_counts[n][gram])
            ref_total = sum(ref_counts[n].values())
            # an order the reference is too short to have isn't held against the translation
            hyp_total = sum(hyp_counts[n].values()) if ref_total > 0 else 0
            stats += [hyp_total, ref_total, shared]
        score = chrf_from_stats(stats, max_n)
        if score > best_score:  # keep the reference that suits this translation best
            best, best_score = stats, score
    return best
```

Probamos con la palabra de la imagen y con la frase de la lección 3 sobre la investigadora, en la que dos palabras rusas pierden su terminación femenina:

```python
pairs = [
    ("сказал", "сказала"),
    ("Исследователь сказал, что она устала.", "Исследовательница сказала, что она устала."),
]
for hypothesis, reference in pairs:
    ours = chrf_from_stats(chrf_stats(hypothesis, [reference]))
    theirs = sacrebleu.sentence_chrf(hypothesis, [reference]).score
    assert abs(ours - theirs) < 1e-9
    bleu = sacrebleu.sentence_bleu(hypothesis, [reference]).score
    print(f"{hypothesis} | chrF {ours:.1f}, sentence BLEU {bleu:.1f}")
```

<pre class="tfs-printed" markdown="0"><code>сказал | chrF 77.6, sentence BLEU 0.0
Исследователь сказал, что она устала. | chrF 73.4, sentence BLEU 61.5</code></pre>

En la palabra suelta, chrF reconoce casi todo el mérito y BLEU, ninguno. En la frase de la investigadora, con el error que de verdad cometieron los modelos de la lección 3, las dos métricas son generosas, y chrF más, porque las dos palabras equivocadas solo se apartan de las correctas en la terminación.

Esa es la fuerza de chrF y también su debilidad. De esas terminaciones depende que una mujer esté hablando de sí misma o que un hombre hable de otra persona.

Ahora el conjunto de prueba, y de nuevo la comparación con sacreBLEU:

```python
chrf_rows = {}
for row in scores:
    system = row["system"]
    stats = []
    for hypothesis, reference in zip(test[system], test.ru):
        stats.append(chrf_stats(hypothesis, [reference]))
    chrf_rows[system] = np.array(stats)
    row["chrF"] = chrf_from_stats(chrf_rows[system])
    theirs = sacrebleu.corpus_chrf(list(test[system]), [list(test.ru)]).score
    assert abs(row["chrF"] - theirs) < 1e-6
    # chrF++: words and word pairs added to the characters (below)
    chrf_plus = sacrebleu.CHRF(word_order=2)
    row["chrF++"] = chrf_plus.corpus_score(list(test[system]), [list(test.ru)]).score
table(pd.DataFrame(scores), digits=1)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">system</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF++</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ours, greedy</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">39.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">57.9</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ours, beam</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40.8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">59.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.7</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">45.4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">65.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64.2</td></tr></tbody></table></div>

También aquí la coincidencia es exacta. chrF pone los sistemas en el mismo orden que BLEU, con números más altos, porque cualquier traducción comparte con su referencia más caracteres que palabras enteras.

La última columna es **chrF++**<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Popović, 2017. aclanthology.org.">5</a>]</sup>, `word_order=2` en sacreBLEU, o sea, chrF con las palabras sueltas y los pares de palabras contados junto a los caracteres. Aquí cambia poco. En el artículo original las palabras sueltas ayudaban en ruso y los pares no, y Popović sugirió que se debía a la rica morfología del idioma y a la libertad con que ordena las palabras.

## 6. Varias referencias por frase
{: id="6-several-references-per-sentence"}

Volvamos a la imagen del principio. Tatoeba guarda todas las traducciones que han ido añadiendo los voluntarios, y por eso muchas frases inglesas de nuestro conjunto de prueba traen varias referencias. ¿Cuántas?

```python
# all the references of each English sentence
references = test.groupby("en", sort=False).ru.apply(list)
counts = references.apply(len).value_counts().sort_index()

fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.bar(counts.index, counts.values, color=COLORS["data"])
ax.set_yscale("log")  # the many sentences with one reference next to the few with fifteen
ax.set_xlabel("references per English sentence")
ax.set_ylabel("sentences")
ax.set_title("Most sentences have one reference; some have many")
plt.show()

several = (references.apply(len) > 1).sum()
print("sentences with several references:", several, "of", len(references))
```

<img class="tfs-output" src="/assets/posts/tfs/04/es/output-03.png" alt="La mayoría de las frases tiene una sola referencia; unas pocas, muchas. Número de frases inglesas según las referencias que tienen, en escala logarítmica: con una hay más de 20 000, con dos, varios miles, y con quince, solo dos" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>sentences with several references: 4934 of 29243</code></pre>

Una de las dos frases con más referencias ya la conocemos. Las quince difieren justo en lo que el inglés deja abierto:

```python
most = references.apply(len).idxmax()  # the first sentence with the most references
print(most)
rows = []
for k in range(0, len(references[most]), 3):
    rows.append(references[most][k : k + 3])
token_chips(rows, role="dec", mark_spaces=False)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>Are you coming alone?</code></pre>

<img class="tfs-output" src="/assets/posts/tfs/04/output-04.png" alt="Quince maneras de preguntar en ruso «Are you coming alone?». Cambian el trato (ты o вы), el género (один o одна), el verbo (придёшь o приедешь) y el orden de las palabras" loading="lazy">

Si cada par se puntúa por separado, tal como viene el conjunto, una frase inglesa con quince referencias se traduce una vez y se califica quince. En el Tatoeba Challenge lo saben, y su README avisa de que los datos «crean implícitamente conjuntos de prueba con varias referencias, pero con la normalización equivocada».

El remedio es puntuar cada frase inglesa distinta una sola vez, contra todas sus referencias. Las dos métricas ya lo admiten. BLEU acepta cada n-grama tantas veces como lo tenga la referencia que más lo repite, y toma la longitud de referencia más cercana a la de la traducción; chrF se queda con la referencia que mejor encaja.

Nuestras funciones reciben una lista de referencias. sacreBLEU pide «flujos» (reference streams), y en el flujo k va la k-ésima referencia de cada frase, o `None` si la frase tiene menos.

```python
streams = []
for k in range(references.apply(len).max()):
    stream = []
    for refs in references:
        stream.append(refs[k] if k < len(refs) else None)
    streams.append(stream)

rows = []
for system in SYSTEMS:
    hypotheses = [outputs[system][sentence] for sentence in references.index]
    multi_bleu = [bleu_stats(h, refs) for h, refs in zip(hypotheses, references)]
    multi_chrf = [chrf_stats(h, refs) for h, refs in zip(hypotheses, references)]
    bleu_all = bleu_from_stats(multi_bleu)
    chrf_all = chrf_from_stats(multi_chrf)
    assert abs(bleu_all - sacrebleu.corpus_bleu(hypotheses, streams).score) < 1e-6
    assert abs(chrf_all - sacrebleu.corpus_chrf(hypotheses, streams).score) < 1e-6
    rows.append(
        {
            "system": system,
            "BLEU, first reference": sacrebleu.corpus_bleu(hypotheses, streams[:1]).score,
            "BLEU, all references": bleu_all,
            "chrF, first reference": sacrebleu.corpus_chrf(hypotheses, streams[:1]).score,
            "chrF, all references": chrf_all,
        }
    )
table(pd.DataFrame(rows), digits=1)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">system</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU, first reference</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU, all references</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF, first reference</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF, all references</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ours, greedy</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">39.4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ours, beam</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40.7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">59.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.9</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">46.4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">49.4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">65.8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">67.8</td></tr></tbody></table></div>

También con varias referencias coinciden nuestras funciones y sacreBLEU. Con todas a la vez, cada sistema gana unos puntos de BLEU y de chrF, porque ahora le basta con acertar una de las maneras de decirlo.

El orden sigue igual y las distancias también, así que en este conjunto de prueba las referencias adicionales benefician a todos por igual. Esa es la buena noticia.

La mala es la imagen del principio. Una frase suelta, comparada con una sola referencia, puede recibir una puntuación muy injusta, y si la del corpus es razonable es porque promedia muchas frases.

## 7. COMET
{: id="7-comet"}

BLEU y chrF comparan cadenas de texto. Ninguna sabe que «возможно» y «может быть» significan lo mismo, ni que al perder un «не» («no»), que solo tiene dos letras, la frase pasa a decir lo contrario.

**COMET**<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Rei, R., Stewart, C., Farinha, A. C., Lavie, A. (2020). COMET: A Neural Framework for MT Evaluation. EMNLP.">6</a>]</sup> renuncia a contar. Es una red neuronal entrenada para predecir la puntuación que una persona le daría a una traducción, y para eso lee tres cosas: la frase original, la traducción y la referencia.

Usamos `Unbabel/wmt22-comet-da`, el modelo COMET con referencia que Unbabel publicó en 2022. Cabe entero en un dibujo:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/04/es/comet-light.png" width="760" alt="COMET lee tres frases con un solo codificador. La frase original, la traducción y la referencia pasan por el mismo XLM-R large, de 24 capas; una mezcla ponderada de sus 25 salidas, la de los embeddings incluida, se promedia sobre los tokens y da un vector de 1024 números por frase, s, h y r. Seis combinaciones, h, r, los productos de h por r y de h por s y las distancias entre ellos, suman 6144 rasgos, y una pequeña red feed-forward los convierte en una sola puntuación. Se entrenó para predecir las puntuaciones que daban las personas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/04/es/comet-dark.png" width="760" alt="COMET lee tres frases con un solo codificador. La frase original, la traducción y la referencia pasan por el mismo XLM-R large, de 24 capas; una mezcla ponderada de sus 25 salidas, la de los embeddings incluida, se promedia sobre los tokens y da un vector de 1024 números por frase, s, h y r. Seis combinaciones, h, r, los productos de h por r y de h por s y las distancias entre ellos, suman 6144 rasgos, y una pequeña red feed-forward los convierte en una sola puntuación. Se entrenó para predecir las puntuaciones que daban las personas" loading="lazy">

El codificador es **XLM-R large**<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Conneau, A. et al. (2020). Unsupervised Cross-lingual Representation Learning at Scale. ACL. XLM-R.">7</a>]</sup>, un Transformer codificador como el de la lección 2, de 24 capas, preentrenado con textos en cien idiomas. Lee por separado cada una de las tres frases y la convierte en un vector.

La pequeña red que va encima mira el vector $$h$$ de la traducción junto al $$r$$ de la referencia y al $$s$$ del original. Los productos y las distancias miden, dimensión por dimensión, cuánto se acerca el sentido de la traducción al de las otras dos frases.

Se entrenó con las **evaluaciones directas** (direct assessment, DA) de WMT de 2017 a 2020, traducciones que los anotadores calificaron de 0 a 100. COMET aprendió a predecir esas notas, así que aprendió lo que aquellos anotadores valoraban, fuera lo que fuera. Hasta qué punto coincide COMET con el juicio detenido de un profesional lo veremos en la sección 8.

El paquete oficial se llama `unbabel-comet`, y no lo vamos a instalar. Solo funciona con versiones de NumPy anteriores a la 2.0, y bajar a una de ellas rompería el entorno de este notebook. En un entorno limpio, creado solo para él, falló dos veces antes de puntuar una frase: la primera al importarlo, por un módulo que las versiones recientes de `setuptools` ya no incluyen; la segunda, en su cargador de datos, con la versión actual de PyTorch.

Escribir la pasada hacia adelante de COMET lleva menos trabajo que arreglar todo eso, y de paso vemos qué hay dentro de la métrica. Empezamos por su configuración, un archivo pequeño del Hub:

```python
COMET_REPO = "Unbabel/wmt22-comet-da"
with open(hf_hub_download(COMET_REPO, "hparams.yaml")) as f:
    print(f.read())
```

<pre class="tfs-printed" markdown="0"><code>activations: Tanh
batch_size: 4
class_identifier: regression_metric
dropout: 0.1
encoder_learning_rate: 1.0e-06
encoder_model: XLM-RoBERTa
final_activation: null
hidden_sizes:
- 3072
- 1024
keep_embeddings_frozen: true
layer: mix
layer_norm: false
layer_transformation: sparsemax
layerwise_decay: 0.95
learning_rate: 1.5e-05
loss: mse
nr_frozen_epochs: 0.3
optimizer: AdamW
pool: avg
pretrained_model: xlm-roberta-large
train_data:
- data/1720-da.csv
validation_data:
- data/wmt-ende-newstest2021.csv
- data/wmt-enru-newstest2021.csv
- data/wmt-zhen-newstest2021.csv</code></pre>

Lea el archivo como una receta. `pretrained_model: xlm-roberta-large` es el codificador. `layer: mix` y `layer_transformation: sparsemax` dicen qué capas de ese codificador lee COMET; `pool: avg`, cómo se convierte una frase en un solo vector. `hidden_sizes` y `activations` describen la pequeña red que va encima, y `train_data` nombra las evaluaciones directas de WMT de 2017 a 2020.

El checkpoint es un archivo de 2,3 GB lleno de tensores. Con `weights_only=True`, `torch.load` rechaza todo lo que no sea un tensor o un valor simple, y así un checkpoint descargado no puede ejecutar código en su computadora. Esto es lo que hay en él aparte del codificador:

```python
checkpoint_path = hf_hub_download(COMET_REPO, "checkpoints/model.ckpt")
weights = torch.load(checkpoint_path, map_location="cpu", weights_only=True)["state_dict"]

rows = []
for name, tensor in weights.items():
    if not name.startswith("encoder.") and "scalar_parameters" not in name:
        rows.append({"tensor": name, "shape": str(tuple(tensor.shape))})
layer_scores = []
for name in weights:
    if "scalar_parameters" in name:
        layer_scores.append(weights[name])
shape = f"{len(layer_scores)} × (1,)"
rows.append({"tensor": "layerwise_attention.scalar_parameters.*", "shape": shape})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">tensor</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">shape</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layerwise_attention.gamma</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1,)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layerwise_attention.dropout_mask</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(25,)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layerwise_attention.dropout_fill</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(25,)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">estimator.ff.0.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(3072, 6144)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">estimator.ff.0.bias</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(3072,)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">estimator.ff.3.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1024, 3072)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">estimator.ff.3.bias</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1024,)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">estimator.ff.6.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1, 1024)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">estimator.ff.6.bias</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1,)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layerwise_attention.scalar_parameters.*</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">25 × (1,)</td></tr></tbody></table></div>

Junto al codificador hay solo dos piezas pequeñas: los 25 valores que mezclan las salidas de XLM-R, con un factor de escala `gamma`, y las tres capas lineales del regresor. Los tensores `dropout_mask` y `dropout_fill` se usan solo en el entrenamiento.

### El codificador
{: id="the-encoder"}

El checkpoint guarda los pesos de XLM-R tal como quedaron después de entrenar COMET, de modo que construimos un XLM-R large vacío a partir de su archivo de configuración y lo llenamos con ellos. El tokenizador es el del propio XLM-R; COMET no lo cambia.

```python
from transformers import AutoConfig, XLMRobertaModel

XLMR = "FacebookAI/xlm-roberta-large"
xlmr_tokenizer = AutoTokenizer.from_pretrained(XLMR)
encoder = XLMRobertaModel(AutoConfig.from_pretrained(XLMR), add_pooling_layer=False)

encoder_weights = {}
for name, tensor in weights.items():
    if name.startswith("encoder.model."):
        encoder_weights[name.removeprefix("encoder.model.")] = tensor
missing, unexpected = encoder.load_state_dict(encoder_weights, strict=False)
print("missing:", missing, " unexpected:", unexpected)
encoder = encoder.to(device).eval()
print(sum(p.numel() for p in encoder.parameters()), "parameters in the encoder")
```

<pre class="tfs-printed" markdown="0"><code>missing: []  unexpected: [&#x27;embeddings.position_ids&#x27;]
558840832 parameters in the encoder</code></pre>

No falta nada. El único tensor inesperado, `position_ids`, es una tabla de posiciones 0, 1, 2… que las versiones nuevas de `transformers` calculan en vez de guardar.

### Una mezcla de capas y sparsemax
{: id="a-mix-of-layers-and-sparsemax"}

`layer: mix` quiere decir que COMET no se conforma con la última capa de XLM-R. Toma las 25 salidas, la de los embeddings y la de cada una de las 24 capas, y las suma con pesos aprendidos. Las capas bajas saben más de las palabras; las altas, de su significado en contexto. El entrenamiento decidió cuánto tomar de cada una.

Los 25 valores aprendidos se convierten en pesos con **sparsemax**<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Martins, A., Astudillo, R. (2016). From Softmax to Sparsemax. ICML.">8</a>]</sup> en lugar de softmax. Las dos transforman una lista cualquiera de valores en pesos no negativos que suman 1, pero sparsemax puede además dar un peso de cero exacto:

$$\operatorname{sparsemax}(\mathbf{z})_i = \max(z_i - \tau,\ 0).$$

$$\tau$$ es el único umbral con el que los pesos suman 1. Lo que cae por debajo se queda en cero; lo que está por encima conserva la distancia que lo separa del umbral. Para hallar $$\tau$$ se ordenan los valores de mayor a menor, $$z_{(1)} \ge z_{(2)} \ge
\dots$$; sobreviven los $$k$$ primeros, con el mayor $$k$$ que cumple $$1 + k\, z_{(k)} > \sum_{j \le k} z_{(j)}$$, y entonces $$\tau = \big(\sum_{j \le k} z_{(j)} - 1\big) / k$$.

```python
def sparsemax(z):
    z_sorted, _ = z.sort(descending=True)
    k = torch.arange(1, len(z) + 1, dtype=z.dtype)
    cumulative = z_sorted.cumsum(dim=0)
    survivors = (1 + k * z_sorted > cumulative).sum()  # how many weights stay above zero
    tau = (cumulative[survivors - 1] - 1) / survivors
    return (z - tau).clamp(min=0)
```

No es evidente que baste con ordenar, así que lo comprobamos con la propia definición: buscamos por bisección, un método de lo más elemental, el $$\tau$$ con el que los pesos suman 1, y comparamos.

```python
def sparsemax_by_search(z, steps=100):
    low, high = z.min().item() - 1, z.max().item()
    for _ in range(steps):
        tau = (low + high) / 2
        if (z - tau).clamp(min=0).sum() > 1:  # threshold too low: the sum is over 1
            low = tau
        else:
            high = tau
    return (z - tau).clamp(min=0)


for z in [torch.tensor([2.0, 1.0, -1.0]), torch.tensor([0.5, 0.3, 0.1])]:
    assert torch.allclose(sparsemax(z), sparsemax_by_search(z), atol=1e-6)
    shown_sparsemax = [round(x, 3) for x in sparsemax(z).tolist()]
    shown_softmax = [round(x, 3) for x in z.softmax(dim=0).tolist()]
    shown_z = [round(x, 1) for x in z.tolist()]
    print(shown_z, "→ sparsemax", shown_sparsemax, " softmax", shown_softmax)
```

<pre class="tfs-printed" markdown="0"><code>[2.0, 1.0, -1.0] → sparsemax [1.0, 0.0, 0.0]  softmax [0.705, 0.259, 0.035]
[0.5, 0.3, 0.1] → sparsemax [0.533, 0.333, 0.133]  softmax [0.402, 0.329, 0.269]</code></pre>

En el primer ejemplo todo el peso va al valor más alto, porque los demás quedan demasiado lejos. El segundo conserva los tres. Ahora, las 25 salidas que lee COMET:

```python
layer_scores = torch.cat(layer_scores)
layer_weights = sparsemax(layer_scores)
assert torch.allclose(layer_weights, sparsemax_by_search(layer_scores), atol=1e-5)
gamma = weights["layerwise_attention.gamma"]

fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.bar(range(len(layer_weights)), layer_weights, color=COLORS["enc"])
for layer, weight in enumerate(layer_weights.tolist()):
    if weight == 0:
        ax.text(layer, 0.002, "0", ha="center", fontsize=8, color=COLORS["dec"])
ax.set_xlabel("XLM-R output (0: the embeddings, 24: the last layer)")
ax.set_ylabel("weight")
ax.set_title("How much of each layer COMET uses")
plt.show()
print("layers with weight exactly 0:", (layer_weights == 0).nonzero().flatten().tolist())
print("the mix is multiplied by gamma =", round(gamma.item(), 3))
```

<img class="tfs-output" src="/assets/posts/tfs/04/es/output-05.png" alt="Cuánto toma COMET de cada capa de XLM-R. El peso mayor, algo más de 0,08, es el de los embeddings (salida 0); baja capa a capa hasta el cero exacto de la 8 y la 9, y desde la 13 hasta la última, la 24, se mantiene entre 0,04 y 0,07" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>layers with weight exactly 0: [8, 9]
the mix is multiplied by gamma = 0.836</code></pre>

COMET se apoya sobre todo en los embeddings y en las primeras capas, ignora por completo dos del medio y reparte casi todo lo demás por la mitad superior. Las capas bajas llevan las palabras mismas; las altas, su significado en contexto. Una métrica de traducción necesita las dos cosas.

### De las frases a la puntuación
{: id="from-sentences-to-a-score"}

El vector de una frase es la mezcla de capas promediada sobre sus tokens, sin contar los de relleno. Con los tres vectores se forman los rasgos del dibujo, y los rasgos entran en una red feed-forward de tres capas lineales con $$\tanh$$ entre una y otra. El checkpoint numera las capas contando el dropout que hay en medio (0, 3, 6); nosotros, sin contarlo (0, 2, 4).

```python
@torch.no_grad()
def embed(texts):
    batch = xlmr_tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                           max_length=510).to(device)
    layers = encoder(**batch, output_hidden_states=True).hidden_states  # 25 × (B, T, 1024)
    mixed = 0
    for weight, layer in zip(layer_weights.tolist(), layers):
        mixed = mixed + weight * layer
    mixed = gamma.item() * mixed
    mask = batch["attention_mask"].unsqueeze(-1).float()
    return (mixed * mask).sum(dim=1) / mask.sum(dim=1)  # the mean over real tokens


estimator = torch.nn.Sequential(
    torch.nn.Linear(6144, 3072),
    torch.nn.Tanh(),
    torch.nn.Linear(3072, 1024),
    torch.nn.Tanh(),
    torch.nn.Linear(1024, 1),
)
for ours, theirs in [(0, 0), (2, 3), (4, 6)]:
    estimator[ours].weight.data = weights[f"estimator.ff.{theirs}.weight"]
    estimator[ours].bias.data = weights[f"estimator.ff.{theirs}.bias"]
estimator = estimator.to(device).eval()
del weights, encoder_weights  # 2.3 GB of tensors we no longer need
```

En un conjunto de prueba la frase original y la referencia son las mismas para todos los sistemas, así que el vector de cada texto distinto se calcula una vez y se guarda. `embed_all` llena un diccionario de vectores y `comet` solo los busca en él.

```python
embeddings = {}


def embed_all(texts, batch_size=64):
    todo = [text for text in dict.fromkeys(texts) if text not in embeddings]
    todo.sort(key=len)  # similar lengths in one batch: little padding
    for start in range(0, len(todo), batch_size):
        chunk = todo[start : start + batch_size]
        for text, vector in zip(chunk, embed(chunk).cpu()):
            embeddings[text] = vector


@torch.no_grad()
def comet(sources, translations, references, batch_size=512):
    embed_all(sources + translations + references)
    scores = []
    for start in range(0, len(translations), batch_size):
        end = start + batch_size
        s = torch.stack([embeddings[t] for t in sources[start:end]]).to(device)
        h = torch.stack([embeddings[t] for t in translations[start:end]]).to(device)
        r = torch.stack([embeddings[t] for t in references[start:end]]).to(device)
        features = torch.cat([h, r, h * r, (h - r).abs(), h * s, (h - s).abs()], dim=1)
        scores += estimator(features).squeeze(1).tolist()
    return scores
```

¿Calcula lo mismo que el paquete oficial? Estas cinco ternas las puntuó `unbabel-comet` 2.2.7 en un entorno aparte, y sus puntuaciones están copiadas aquí. Las nuestras deben coincidir hasta el cuarto decimal:

```python
PACKAGE_SCORES = [  # (source, translation, reference, score from unbabel-comet 2.2.7)
    ("The researcher said she was exhausted.", "Исследователь сказал, что она устала.",
     "Исследовательница сказала, что вымоталась.", 0.873125),
    ("The researcher said she was exhausted.", "Исследовательница сказала, что устала.",
     "Исследовательница сказала, что вымоталась.", 0.906672),
    ("Tom forgot to lock the door.", "Том забыл, чтобы я забыл дверь.",
     "Том забыл запереть дверь.", 0.459986),
    ("Tom forgot to lock the door.", "", "Том забыл запереть дверь.", 0.347070),
    ("Tom forgot to lock the door.", "Tom forgot to lock the door.",
     "Том забыл запереть дверь.", 0.614086),
]
fixture_sources = [row[0] for row in PACKAGE_SCORES]
fixture_translations = [row[1] for row in PACKAGE_SCORES]
fixture_references = [row[2] for row in PACKAGE_SCORES]
ours = comet(fixture_sources, fixture_translations, fixture_references)
for row, mine in zip(PACKAGE_SCORES, ours):
    theirs = row[3]
    assert abs(mine - theirs) < 1e-4
    print(f"{mine:.4f} = {theirs:.4f}  {row[1]!r}")
```

<pre class="tfs-printed" markdown="0"><code>0.8731 = 0.8731  &#x27;Исследователь сказал, что она устала.&#x27;
0.9067 = 0.9067  &#x27;Исследовательница сказала, что устала.&#x27;
0.4600 = 0.4600  &#x27;Том забыл, чтобы я забыл дверь.&#x27;
0.3471 = 0.3471  &#x27;&#x27;
0.6141 = 0.6141  &#x27;Tom forgot to lock the door.&#x27;</code></pre>

Nuestra pasada hacia adelante da las mismas puntuaciones que el paquete, y conviene leerlas con calma. La frase de la investigadora en masculino, como la traducían los modelos de la lección 3, queda a unas centésimas de una traducción correcta. El género equivocado de dos palabras apenas se nota.

Y la frase inglesa, copiada sin traducir, supera a la traducción disparatada que nuestro modelo escribía tras la segunda época. Además, las puntuaciones de COMET no tienen una escala fija. Nada las obliga a quedarse en $$[0, 1]$$, y una traducción vacía recibe, aun así, alrededor de un tercio de punto.

Ahora, el conjunto de prueba. Cada texto distinto pasa una sola vez por el codificador, y por eso los tres sistemas cuestan poco más que uno:

```python
start = time.perf_counter()
for row in scores:
    system = row["system"]
    test[f"COMET {system}"] = comet(list(test.en), list(test[system]), list(test.ru))
    row["COMET"] = test[f"COMET {system}"].mean()  # the system's score: the mean over pairs
print("embedded", len(embeddings), "texts in", round(time.perf_counter() - start), "s")
table(pd.DataFrame(scores), digits=3)
```

<pre class="tfs-printed" markdown="0"><code>embedded 110313 texts in 364 s</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">system</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF++</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ours, greedy</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">39.648</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.416</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">57.868</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.862</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ours, beam</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40.840</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">59.267</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.706</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.875</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">45.386</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">65.093</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64.150</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.932</td></tr></tbody></table></div>

El orden es el mismo de antes: opus-mt-en-ru, la búsqueda en haz, la decodificación voraz. En la escala de COMET las distancias parecen pequeñas, pero sus puntuaciones se concentran cerca del máximo, y unas centésimas de promedio separan a un buen traductor de uno mediocre. Un número de COMET solo dice algo al lado de otro.

Queda la frase del principio de la lección. Esta es la traducción de opus-mt-en-ru frente a cada una de sus quince referencias, según las tres métricas:

```python
hero_refs = references[HERO]
hero_translation = outputs["opus-mt-en-ru"][HERO]
hero_comet = comet([HERO] * len(hero_refs), [hero_translation] * len(hero_refs), hero_refs)
rows = []
for reference, comet_score in zip(hero_refs, hero_comet):
    rows.append(
        {
            "reference": reference,
            "BLEU": sacrebleu.sentence_bleu(hero_translation, [reference]).score,
            "chrF": sacrebleu.sentence_chrf(hero_translation, [reference]).score,
            "COMET": comet_score,
        }
    )
print("opus-mt-en-ru:", hero_translation)
table(pd.DataFrame(rows).sort_values("COMET", ascending=False), digits=2)
```

<pre class="tfs-printed" markdown="0"><code>opus-mt-en-ru: Ты идёшь одна?</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">reference</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты придёшь одна?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35.36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">70.55</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.95</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты одна придёшь?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">21.02</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">38.93</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.94</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты придёшь один?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">45.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.94</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты один придёшь?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30.61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.93</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Вы придёте одна?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31.95</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">29.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.92</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Вы одна придёте?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">23.53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.92</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты приедешь одна?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35.36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.37</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.92</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты одна приедешь?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">21.02</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">23.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.92</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Вы придёте один?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15.97</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15.21</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.91</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Вы один придёте?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15.97</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15.21</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты один приедешь?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15.31</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Вы приедете одна?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31.95</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22.80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.89</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Вы одна приедете?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.88</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Вы приедете один?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15.97</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.35</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.86</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Вы один приедете?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15.97</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.35</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.85</td></tr></tbody></table></div>

<p class="takeaway" markdown="1">BLEU y chrF dan saltos según cómo esté redactada cada referencia, de 15,97 a 35,36 y de 9,35 a 70,55; COMET da por buena la traducción frente a las quince.</p>

COMET también prefiere unas referencias a otras, las de redacción más parecida, pero sus puntuaciones varían menos de una décima, mientras que las de chrF recorren más de media escala. Es la distancia que hay entre comparar cadenas y comparar significados.

## 8. Las métricas frente a los traductores profesionales
{: id="8-metrics-against-professional-translators"}

Una métrica es un modelo del juicio humano, y se pone a prueba como cualquier modelo, con datos que no ha visto.

Los juicios humanos más cuidadosos de que disponemos son las puntuaciones **MQM**<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Freitag, M. et al. (2021). Experts, Errors, and Context: A Large-Scale Study of Human Evaluation for Machine Translation. TACL. MQM.">9</a>]</sup>. Unos traductores profesionales marcan cada error de una traducción, lo clasifican (fidelidad, fluidez, terminología…) y valoran su gravedad. La puntuación es la suma ponderada de los errores, con signo menos, y cero significa impecable.

Para la competencia de métricas de WMT22<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Referencia 10: Freitag, M. et al. (2022). Results of WMT22 Metrics Shared Task: Stop Using BLEU – Neural Metrics Are Better and More Robust. WMT.">10</a>]</sup> se puntuaron así, segmento a segmento, traducciones del inglés al ruso de noticias, redes sociales, comercio electrónico y conversaciones. Las puntuaciones publicadas abarcan 15 sistemas con los mismos segmentos y son posteriores a los datos de entrenamiento de COMET, que acaban en 2020:

```python
MQM_REPO = "RicardoRei/wmt-mqm-human-evaluation"
mqm_path = hf_hub_download(MQM_REPO, "train.csv", repo_type="dataset")
mqm = pd.read_csv(mqm_path)
mqm = mqm[(mqm.lp == "en-ru") & (mqm.year == 2022)].reset_index(drop=True)
if SMOKE:
    kept = set(mqm.src.drop_duplicates().head(20))
    mqm = mqm[mqm.src.isin(kept)].reset_index(drop=True)
print("segments:", len(mqm), "systems:", mqm.system.nunique())
table(mqm[["src", "mt", "score", "system"]].sample(4, random_state=SEED))
```

<pre class="tfs-printed" markdown="0"><code>segments: 19725 systems: 15</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">src</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">mt</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">score</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">system</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">He might left it there.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Он мог оставить его там.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">JDExploreAcademy</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Repairing your #PRS_ORG# account on eReader</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Восстановление учетной записи #PRS_ORG# на eReader</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Online-A</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">We are still looking ways to improve our services and this will be noted as a feedback to one of our valued customer.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы все еще ищем способы улучшения наших услуг, и это будет воспринято как подарок одному из наших уважаемых клиентов.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-6.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">QUARTZ_TuneReranking</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">De Klerk died on November 11 aged 85 following a battle with cancer.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Де Клерк умер 11 ноября в возрасте 85 лет после борьбы с раком.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">PROMT</td></tr></tbody></table></div>

Puntuamos cada sistema con nuestras tres métricas, BLEU y chrF sobre todos sus segmentos y COMET como media de las puntuaciones de cada segmento, y ponemos el resultado junto al promedio de los traductores:

```python
start = time.perf_counter()
mqm["COMET"] = comet(list(mqm.src), list(mqm.mt), list(mqm.ref))
print("COMET on", len(mqm), "segments in", round(time.perf_counter() - start), "s")

rows = []
for system, part in mqm.groupby("system"):
    rows.append(
        {
            "system": system,
            "MQM": part.score.mean(),
            "BLEU": sacrebleu.corpus_bleu(list(part.mt), [list(part.ref)]).score,
            "chrF": sacrebleu.corpus_chrf(list(part.mt), [list(part.ref)]).score,
            "COMET": part.COMET.mean(),
        }
    )
judged = pd.DataFrame(rows).sort_values("MQM", ascending=False).reset_index(drop=True)
for metric in ["BLEU", "chrF", "COMET"]:
    judged[f"{metric} rank"] = judged[metric].rank(ascending=False).astype(int)
table(judged, digits=2)
```

<pre class="tfs-printed" markdown="0"><code>COMET on 19725 segments in 116 s</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">system</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">MQM</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU rank</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF rank</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET rank</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Online-W</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1.37</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32.91</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.73</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">bleu_bestmbr</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">36.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.31</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.89</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Online-B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1.94</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35.66</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.89</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Online-G</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-2.03</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">33.39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">59.93</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.89</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">JDExploreAcademy</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-2.08</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">33.21</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.88</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">comet_bestmbr</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-2.09</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">29.46</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56.27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Lan-Bridge</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-2.34</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">33.34</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">59.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.88</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Online-Y</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-2.55</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34.35</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">59.18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.88</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Online-A</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-2.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">33.55</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.44</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.87</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">PROMT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-2.94</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56.47</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.86</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">HuaweiTSC</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-3.40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">31.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56.32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">SRPOL</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-3.68</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56.68</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.86</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">eTranslation</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-3.79</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">29.76</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">55.89</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">QUARTZ_TuneReranking</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-4.06</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">51.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.86</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">M2M100_1.2B-B4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-4.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">28.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">53.18</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.84</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15</td></tr></tbody></table></div>

Mire la parte alta de la tabla. El favorito de los traductores, `Online-W`, un sistema comercial en línea, queda lejos del primer puesto según BLEU.

El primero según BLEU es `bleu_bestmbr`, un sistema que añadieron los organizadores y que escoge, entre muchas traducciones candidatas, la que tiene mejor BLEU frente a las demás. El primero según COMET es `comet_bestmbr`, el mismo truco con un COMET más antiguo. Cada métrica corona al sistema que se construyó para complacerla.

Lo mismo en un gráfico, donde cada punto es un sistema:

```python
LABELLED = ["Online-W", "bleu_bestmbr", "comet_bestmbr", "M2M100_1.2B-B4"]

fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
for ax, metric in zip(axes, ["BLEU", "chrF", "COMET"]):
    ax.scatter(judged.MQM, judged[metric], color=COLORS["muted"], s=24)
    for _, row in judged[judged.system.isin(LABELLED)].iterrows():
        ax.scatter(row.MQM, row[metric], color=COLORS["dec"], s=30)
        point = (row.MQM, row[metric])
        ax.annotate(row.system, point, xytext=(4, 4), textcoords="offset points",
                    fontsize=8)
    ax.set_xlabel("MQM, translators (0 = no errors)")
    ax.set_title(metric)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/04/es/output-06.png" alt="Las tres métricas frente al juicio de los traductores. Cada punto es un sistema; a la derecha, los mejores según MQM, y arriba, los mejores según BLEU, chrF o COMET. Llevan nombre Online-W, el favorito de los traductores; bleu_bestmbr, el primero en BLEU y chrF; comet_bestmbr, el primero en COMET, y M2M100_1.2B-B4, el último para los traductores" loading="lazy">

Todo el gráfico se resume en un número, la **exactitud por pares** (pairwise accuracy)<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Referencia 11: Kocmi, T. et al. (2021). To Ship or Not to Ship: An Extensive Evaluation of Automatic Metrics for Machine Translation. WMT. Pairwise accuracy.">11</a>]</sup>. Se toman los sistemas de dos en dos y se pregunta si la métrica los ordena igual que los traductores. Con 15 sistemas salen 105 pares.

```python
rows = []
for metric in ["BLEU", "chrF", "COMET"]:
    agree, pairs = 0, 0
    for i in range(len(judged)):
        for j in range(i + 1, len(judged)):
            pairs += 1
            human = judged.MQM[i] - judged.MQM[j]
            machine = judged[metric][i] - judged[metric][j]
            if human * machine > 0:  # same sign: same order
                agree += 1
    rows.append({"metric": metric, "pairs in the translators' order": f"{agree} of {pairs}",
                 "accuracy": agree / pairs})
table(pd.DataFrame(rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">metric</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">pairs in the translators&#x27; order</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">accuracy</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BLEU</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">82 of 105</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.781</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">chrF</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">89 of 105</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.848</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">COMET</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">93 of 105</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.886</td></tr></tbody></table></div>

COMET es la que más pares ordena igual que los traductores; chrF acierta algunos menos, y BLEU es la que menos acierta. Es, en miniatura, el resultado de la competencia de métricas de WMT22, donde BLEU quedó última entre 13 métricas con referencia. Y coincide con lo que encontraron Kocmi y sus colegas, que examinaron 3344 pares de sistemas y concluyeron:

<blockquote class="pull" markdown="1">
No usen BLEU: es inferior a otras métricas y se ha abusado de ella.

<cite>Kocmi et al. (2021)</cite>
</blockquote>

Ni COMET ni ninguna otra métrica acierta en todos los pares.

## 9. Traducciones estropeadas adrede
{: id="9-translations-broken-on-purpose"}

Con 15 sistemas se ve cómo ordena una métrica los sistemas enteros, pero no *en qué* se fija. Para saberlo hay que fabricar traducciones cuya calidad conozcamos.

Las buenas salen del conjunto de prueba. Cuando una frase tiene dos referencias distintas, la segunda es una traducción tan correcta como la primera, y la puntuamos comparándola con ella. Las malas las hacemos nosotros: tomamos la primera referencia, le causamos un daño pequeño y conocido, y puntuamos la copia dañada contra la original.

Una métrica que entienda de traducción debe preferir la otra traducción correcta a la copia dañada, aunque la copia comparta con la referencia casi todas las palabras. Estropeamos las frases de cinco maneras:

```python
def breakages(reference, english):
    broken = {}
    if re.search(r"(?i)(?<![а-яё])не\s", reference):  # «не» as a word: drop it
        without = re.sub(r"(?i)(?<![а-яё])не\s", "", reference, count=1)
        broken["«не» dropped"] = without[:1].upper() + without[1:]
    if "Том" in reference:  # Tom is a different person now, in any case form
        broken["Tom becomes John"] = reference.replace("Том", "Джон")
    words = reference.rstrip(".!?").split()
    if len(words) >= 4:
        ending = reference[len(reference.rstrip(".!?")) :]
        broken["last word dropped"] = " ".join(words[:-1]) + ending
    broken["left in English"] = english
    if has_yo(reference):  # not an error at all: the control
        broken["ё written as е"] = without_yo(reference)
    return broken


print(breakages("Том не знает, где Мэри живёт.", "Tom doesn't know where Mary lives."))
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;«не» dropped&#x27;: &#x27;Том знает, где Мэри живёт.&#x27;, &#x27;Tom becomes John&#x27;: &#x27;Джон не знает, где Мэри живёт.&#x27;, &#x27;last word dropped&#x27;: &#x27;Том не знает, где Мэри.&#x27;, &#x27;left in English&#x27;: &quot;Tom doesn&#x27;t know where Mary lives.&quot;, &#x27;ё written as е&#x27;: &#x27;Том не знает, где Мэри живет.&#x27;}</code></pre>

La última es el control. Con la ё escrita como е la traducción es la misma en otra tipografía, así que sigue siendo tan correcta como la otra, y da igual cuál prefiera la métrica. Lo que importa es cuánto descuenta cada una por el cambio de letra, y eso se ve en la tabla de más abajo.

```python
rows = []
for english, refs in references.items():
    distinct = list(dict.fromkeys(refs))
    if len(distinct) < 2:
        continue
    first, other = distinct[0], distinct[1]
    for kind, broken in breakages(first, english).items():
        row = {"en": english, "reference": first, "other": other, "kind": kind}
        rows.append({**row, "broken": broken})
stress = pd.DataFrame(rows)
print(stress.kind.value_counts().to_string())
```

<pre class="tfs-printed" markdown="0"><code>kind
left in English      4934
last word dropped    4217
«не» dropped         1063
Tom becomes John      763
ё written as е        663</code></pre>

```python
stress["COMET other"] = comet(list(stress.en), list(stress.other), list(stress.reference))
stress["COMET broken"] = comet(list(stress.en), list(stress.broken), list(stress.reference))
for metric, score in [("BLEU", sacrebleu.sentence_bleu), ("chrF", sacrebleu.sentence_chrf)]:
    other, broken = [], []
    for row in stress.itertuples():
        other.append(score(row.other, [row.reference]).score)
        broken.append(score(row.broken, [row.reference]).score)
    stress[f"{metric} other"] = other
    stress[f"{metric} broken"] = broken

KINDS = ["«не» dropped", "Tom becomes John", "last word dropped", "left in English",
         "ё written as е"]  # the last one is no error at all
METRICS = ["BLEU", "chrF", "COMET"]
preferred = np.zeros((len(KINDS), len(METRICS)))
for i, kind in enumerate(KINDS):
    part = stress[stress.kind == kind]
    for j, metric in enumerate(METRICS):
        preferred[i, j] = (part[f"{metric} other"] > part[f"{metric} broken"]).mean()

heatmap(preferred, rows=KINDS, cols=METRICS, annotate=True, fmt="{:.0%}", vmax=1, cell=0.6,
        title="How often the metric prefers the other correct translation")
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/04/es/output-07.png" alt="Con qué frecuencia la métrica prefiere la otra traducción correcta. Si falta «не», BLEU lo hace en el 23% de los casos, chrF en el 15% y COMET en el 77%; si Tom pasa a ser John, 15%, 20% y 22%; si falta la última palabra, 9%, 43% y 92%; si la frase se queda en inglés, 99%, 100% y 100%; si la ё se escribe como е, 24%, 17% y 16%" loading="lazy">

Lea las filas una a una. El inglés sin traducir lo detectan todas, porque no comparte ninguna palabra con la referencia. Cuando falta la última palabra, BLEU y chrF siguen prefiriendo la copia dañada la mayoría de las veces; COMET, muy pocas.

Sin su «не» la frase dice lo contrario, y aun así BLEU y chrF suelen preferirla a una paráfrasis correcta. COMET acierta en la mayoría de los casos, aunque ni mucho menos en todos.

Que Tom se convierta en John engaña a las tres. En BLEU y chrF era de esperar, porque es una palabra entre muchas. En COMET es un punto ciego conocido: [Amrhein y Sennrich (2022)](https://aclanthology.org/2022.aacl-main.83/) encontraron que los modelos COMET «no son lo bastante sensibles a las discrepancias en números y nombres propios».

Los promedios muestran lo mismo desde otro ángulo. Así puntúa cada métrica, en sus propias unidades, las copias dañadas y la otra traducción correcta:

```python
rows = []
for kind in KINDS:
    part = stress[stress.kind == kind]
    row = {"translation": f"the reference, {kind}", "sentences": len(part)}
    for metric in METRICS:
        row[metric] = part[f"{metric} broken"].mean()
    rows.append(row)
others = stress.drop_duplicates("en")
row = {"translation": "another correct translation", "sentences": len(others)}
for metric in METRICS:
    row[metric] = others[f"{metric} other"].mean()
rows.append(row)
table(pd.DataFrame(rows), digits=2)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">translation</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">sentences</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the reference, «не» dropped</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,063</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.22</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">83.88</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.92</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the reference, Tom becomes John</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">763</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">66.16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">81.75</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.97</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the reference, last word dropped</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,217</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64.47</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">72.88</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.80</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the reference, left in English</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,934</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.82</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.62</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the reference, ё written as е</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">663</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">53.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">82.76</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.97</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">another correct translation</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,934</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">66.76</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.95</td></tr></tbody></table></div>

Según BLEU, una frase a la que le falta su «не» es mucho mejor que una traducción correcta con otras palabras, y escribir е por ё sale más caro que decir lo contrario. chrF es más indulgente con las letras e igual de ciega para el sentido.

COMET apenas descuenta por la ё, y hace bien. Sus números caben en una franja estrecha, pero los ordena, salvo en los nombres, más o menos como lo haría un lector.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

Toda métrica tiene algún punto ciego. Antes de fiarse de una, averigüe cuál es el suyo.
</div>

## 10. Qué diferencias son reales
{: id="10-the-paired-bootstrap-which-differences-are-real"}

Volvamos a nuestros sistemas. Todas las puntuaciones de arriba se midieron con un solo conjunto de prueba, y un conjunto de prueba es una muestra. Con otras frases los números saldrían algo distintos.

¿Es de verdad mejor la búsqueda en haz que la decodificación voraz, o tuvo suerte con estas frases? El propio conjunto puede contestarlo.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/04/es/bootstrap-light.png" width="760" alt="El bootstrap pareado en un conjunto de juguete de 8 frases. Se sacan 8 frases con reposición, de modo que unas salen dos veces y otras ninguna, se puntúan los dos sistemas con la misma muestra y se anota la diferencia. En el conjunto entero gana A, pero en algunas muestras gana B. Tras mil repeticiones, la parte de las muestras en que A supera a B dice cuánta seguridad cabe tener" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/04/es/bootstrap-dark.png" width="760" alt="El bootstrap pareado en un conjunto de juguete de 8 frases. Se sacan 8 frases con reposición, de modo que unas salen dos veces y otras ninguna, se puntúan los dos sistemas con la misma muestra y se anota la diferencia. En el conjunto entero gana A, pero en algunas muestras gana B. Tras mil repeticiones, la parte de las muestras en que A supera a B dice cuánta seguridad cabe tener" loading="lazy">

El **bootstrap pareado** (paired bootstrap resampling)<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Referencia 12: Koehn, P. (2004). Statistical Significance Tests for Machine Translation Evaluation. EMNLP. The paired bootstrap.">12</a>]</sup> fabrica conjuntos de prueba nuevos con el que ya tenemos. Saca al azar tantas frases como hay en él, con reposición, de modo que unas salen dos veces y otras ninguna. Los dos sistemas se puntúan con la misma muestra y se anota la diferencia.

Mil muestras dan mil diferencias. En palabras de Koehn, «si un sistema supera al otro, pongamos, el 95% de las veces, concluimos que es mejor con un 95% de significación estadística».

Cuesta poco, porque ya tenemos guardadas las estadísticas de cada frase. Una muestra es una lista de números de frase; BLEU y chrF se calculan con las sumas de las filas correspondientes, y COMET es la media de las puntuaciones de esas frases.

```python
def corpus_score(metric, system, rows):
    if metric == "BLEU":
        return bleu_from_stats(bleu_rows[system][rows].sum(axis=0))
    if metric == "chrF":
        return chrf_from_stats(chrf_rows[system][rows].sum(axis=0))
    return test[f"COMET {system}"].to_numpy()[rows].mean()


def paired_bootstrap(a, b, metric, subset=None, draws=1000):
    pool = np.arange(len(test)) if subset is None else np.flatnonzero(subset)
    rng = np.random.default_rng(SEED)
    differences = []
    for _ in range(draws):
        rows = rng.choice(pool, size=len(pool), replace=True)  # the same draw for both
        differences.append(corpus_score(metric, a, rows) - corpus_score(metric, b, rows))
    return np.array(differences)
```

```python
COMPARISONS = [("ours, beam", "ours, greedy"), ("opus-mt-en-ru", "ours, beam")]
rows, all_differences = [], {}
for a, b in COMPARISONS:
    for metric in METRICS:
        differences = paired_bootstrap(a, b, metric)
        all_differences[(a, b, metric)] = differences
        everything = np.arange(len(test))
        whole = corpus_score(metric, a, everything) - corpus_score(metric, b, everything)
        low, high = np.percentile(differences, [2.5, 97.5])
        wins = f"{(differences > 0).mean():.1%}"
        rows.append({"A − B": f"{a} − {b}", "metric": metric, "on the test set": whole,
                     "95% of draws from": low, "to": high, "A wins in": wins})
table(pd.DataFrame(rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">A − B</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">metric</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">on the test set</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">95% of draws from</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">to</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">A wins in</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ours, beam − ours, greedy</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BLEU</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.191</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.968</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.389</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100.0%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ours, beam − ours, greedy</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">chrF</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.852</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.739</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.952</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100.0%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ours, beam − ours, greedy</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">COMET</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.014</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.013</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.014</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100.0%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">opus-mt-en-ru − ours, beam</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BLEU</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.547</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.177</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.906</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100.0%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">opus-mt-en-ru − ours, beam</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">chrF</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.826</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.520</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.131</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100.0%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">opus-mt-en-ru − ours, beam</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">COMET</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.057</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.055</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.058</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100.0%</td></tr></tbody></table></div>

En el conjunto entero ninguna de estas diferencias ofrece dudas. La búsqueda en haz supera a la decodificación voraz, y opus-mt-en-ru a las dos, en cada una de las mil muestras y según las tres métricas. Con decenas de miles de frases de prueba, hasta una diferencia de un punto de BLEU es segura.

```python
fig, axes = plt.subplots(1, 3, figsize=(11, 2.8))
for ax, metric in zip(axes, METRICS):
    differences = all_differences[("ours, beam", "ours, greedy", metric)]
    ax.hist(differences, bins=40, color=COLORS["enc"])
    ax.axvline(0, color=COLORS["dec"], linewidth=1)
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))  # a few readable ticks
    ax.set_title(f"{metric}: beam − greedy", fontsize=10)
    ax.set_yticks([])
axes[0].set_ylabel("draws")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/04/es/output-08.png" alt="Mil diferencias entre la búsqueda en haz y la decodificación voraz. Tres histogramas, uno por métrica, con la línea del cero en rojo: en BLEU las diferencias se agrupan alrededor de 1,2, en chrF alrededor de 0,85 y en COMET alrededor de 0,014, y ninguna toca el cero" loading="lazy">

Ninguna de las mil diferencias cruza el cero. Es un lujo, porque los conjuntos de prueba de los artículos suelen tener mil o dos mil frases. Saquemos del nuestro otros más pequeños y preguntémosle otra vez al bootstrap con qué frecuencia gana la búsqueda en haz:

```python
rng = np.random.default_rng(SEED)
rows = []
for size in [100, 300, 1_000, 3_000]:
    if size > len(test) // 2:
        break
    small = np.zeros(len(test), dtype=bool)
    small[rng.choice(len(test), size=size, replace=False)] = True  # a random small test set
    row = {"test sentences": size}
    for metric in METRICS:
        differences = paired_bootstrap("ours, beam", "ours, greedy", metric, subset=small)
        row[f"{metric}: beam wins in"] = f"{(differences > 0).mean():.0%}"
    rows.append(row)
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">test sentences</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">BLEU: beam wins in</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">chrF: beam wins in</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">COMET: beam wins in</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">64%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">87%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">98%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">300</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">92%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">98%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">99%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">99%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100%</td></tr></tbody></table></div>

Con cien frases, COMET ya da casi por seguro que la búsqueda en haz es mejor, mientras que BLEU, con esas mismas traducciones, apenas decide mejor que una moneda al aire. Necesita unos cientos de frases más para alcanzar a COMET.

BLEU saca de cada frase un puñado de n-gramas coincidentes, una señal llena de ruido, y hacen falta más frases para que el ruido se compense. Con un conjunto de prueba pequeño, lo que se alcanza a ver depende de la métrica.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

Publique la diferencia con su intervalo de bootstrap o no la publique.
</div>

## 11. Lo que opus-mt-en-ru vio en el entrenamiento
{: id="11-what-opus-mt-en-ru-saw-in-training"}

Falta comprobar una cosa más de nuestra comparación: si el conjunto de prueba es de verdad una prueba para los dos sistemas. En la lección 1 quitamos de nuestros datos de entrenamiento todos los pares que compartían alguna frase con los de prueba.

Con opus-mt-en-ru nadie hizo lo mismo. El propio Tatoeba Challenge lo dice en sus reglas: «¡Los modelos actuales de OPUS-MT no se pueden usar, porque contienen datos de Tatoeba que pueden coincidir con los de prueba de esta versión!».

La ficha del modelo dice que se entrenó con «opus», y la receta de entrenamiento de OPUS-MT de entonces tomaba todos los corpus que OPUS tenía para el par de idiomas. Apartaba 10 000 pares de Tatoeba para validación y prueba, y añadía el resto a los datos de entrenamiento.

La versión de Tatoeba que OPUS tenía entonces se había publicado en julio de 2019. La descargamos (son 15 MB) y buscamos en ella nuestros pares de prueba:

```python
OPUS_TATOEBA = "https://object.pouta.csc.fi/OPUS-Tatoeba/v20190709/moses/en-ru.txt.zip"
archive = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(OPUS_TATOEBA).read()))
opus_en = archive.read("Tatoeba.en-ru.en").decode().splitlines()
opus_ru = archive.read("Tatoeba.en-ru.ru").decode().splitlines()
print("pairs in OPUS Tatoeba v20190709:", len(opus_en))

opus_pairs = set()
for en, ru in zip(opus_en, opus_ru):
    opus_pairs.add((normalize(en), normalize(ru)))  # normalized like our test set
seen = []
for en, ru in zip(test.en, test.ru):
    seen.append((en, ru) in opus_pairs)
test["seen by opus-mt"] = seen
print(f"test pairs in it: {test['seen by opus-mt'].sum()} of {len(test)}")
```

<pre class="tfs-printed" markdown="0"><code>pairs in OPUS Tatoeba v20190709: 487196
test pairs in it: 9714 of 36385</code></pre>

Alrededor de una cuarta parte de nuestro conjunto de prueba ya era pública, en pares listos para entrenar, medio año antes de que se entrenara opus-mt-en-ru. Y la receta de OPUS-MT incorporaba al entrenamiento todos esos pares, salvo los diez mil que apartaba.

¿Le sirvió? Puntuamos las dos partes por separado. Nuestro modelo hace de control, porque no vio ninguno de esos pares. Si a él también le resulta más fácil la parte «vista», la causa estará en las propias frases y no en la memoria.

```python
rows = []
for system in SYSTEMS:
    for flag, part_name in [(True, "seen by opus-mt"), (False, "not seen")]:
        rows_of_part = np.flatnonzero(test["seen by opus-mt"].to_numpy() == flag)
        part = test.iloc[rows_of_part]
        rows.append(
            {
                "system": system,
                "part": part_name,
                "pairs": len(part),
                "BLEU": corpus_score("BLEU", system, rows_of_part),
                "chrF": corpus_score("chrF", system, rows_of_part),
                "COMET": corpus_score("COMET", system, rows_of_part),
                "same as reference": (part[system] == part.ru).mean(),
            }
        )
seen_scores = pd.DataFrame(rows)
table(seen_scores, digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">system</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">part</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">pairs</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">same as reference</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ours, greedy</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">seen by opus-mt</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9,714</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">47.893</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64.540</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.898</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.263</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ours, greedy</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">not seen</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26,671</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">36.998</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56.492</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.848</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.175</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ours, beam</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">seen by opus-mt</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9,714</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48.794</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">65.236</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.908</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.273</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ours, beam</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">not seen</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26,671</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">38.262</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">57.386</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.863</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.185</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">seen by opus-mt</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9,714</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">49.162</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">67.182</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.940</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.261</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">not seen</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26,671</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.188</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64.439</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.929</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.208</td></tr></tbody></table></div>

```python
fig, axes = plt.subplots(1, 2, figsize=(10, 3))
for ax, metric in zip(axes, ["BLEU", "COMET"]):
    x = np.arange(len(SYSTEMS))
    for offset, (part_name, color) in zip([-0.2, 0.2], [("seen by opus-mt", COLORS["dec"]),
                                                       ("not seen", COLORS["muted"])]):
        values = seen_scores[seen_scores.part == part_name][metric].to_numpy()
        drawn = ax.bar(x + offset, values, width=0.38, color=color, label=part_name)
        label_format = "%.1f" if metric == "BLEU" else "%.3f"
        ax.bar_label(drawn, fmt=label_format, fontsize=8, padding=2)
    ax.set_xticks(x, SYSTEMS)
    ax.set_title(metric)
    ax.set_ylim(0, seen_scores[metric].max() * 1.35)  # room for the legend
axes[0].legend(fontsize=9, ncol=2, loc="upper left")
plt.tight_layout()
plt.show()

profile = pd.DataFrame({
    "seen by opus-mt": test["seen by opus-mt"],
    "English words": test.en.str.split().apply(len),
    "share with Tom": test.en.str.contains(r"\bTom\b"),
})
table(profile.groupby("seen by opus-mt").mean().reset_index(), digits=3)
```

<img class="tfs-output" src="/assets/posts/tfs/04/es/output-09.png" alt="En los pares que opus-mt pudo ver, todos puntúan más alto. A la izquierda BLEU y a la derecha COMET, en rojo los pares vistos por opus-mt y en gris los demás. Nuestro modelo con búsqueda en haz tiene un BLEU de 48,8 en los vistos y de 38,3 en los otros; opus-mt-en-ru, de 49,2 y 44,2" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">seen by opus-mt</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">English words</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">share with Tom</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">False</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.991</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.168</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.166</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.228</td></tr></tbody></table></div>

A los dos modelos les va mejor en la parte vista, y el nuestro mejora más que opus-mt-en-ru, aunque no había visto nada de ella. Esa parte es, sencillamente, más fácil: son los pares más antiguos de Tatoeba, con frases más cortas y más apariciones de Tom.

Medida así, la memoria de opus-mt-en-ru no se nota. En los pares vistos repite la referencia palabra por palabra algo más a menudo que en los demás, pero no más que nuestro modelo, que no los había visto.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

El rival sí había visto una cuarta parte del examen, y eso no le ayudó. A veces el escándalo se queda en nada, y la única manera de saberlo es medir.
</div>

Una filtración, con todo, sigue siendo una filtración, y la comparación que cuenta es la de los pares que opus-mt no pudo haber visto, con el bootstrap de la sección 10:

```python
unseen = ~test["seen by opus-mt"].to_numpy()
rows = []
for metric in METRICS:
    differences = paired_bootstrap("opus-mt-en-ru", "ours, beam", metric, subset=unseen)
    low, high = np.percentile(differences, [2.5, 97.5])
    rows.append({"metric": metric, "opus-mt − ours, beam": differences.mean(),
                 "95% of draws from": low, "to": high})
table(pd.DataFrame(rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">metric</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">opus-mt − ours, beam</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">95% of draws from</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">to</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BLEU</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.925</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.489</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.377</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">chrF</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.053</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.705</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.414</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">COMET</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.066</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.064</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.067</td></tr></tbody></table></div>

En la parte limpia la ventaja de opus-mt-en-ru es mayor que en el conjunto entero, porque la parte fácil, la que había visto, es justo donde más se le acerca nuestro modelo.

## 12. Dónde se equivoca cada modelo
{: id="12-where-each-model-goes-wrong"}

Un solo número no dice dónde están los errores. Como COMET puntúa cada frase, podemos ordenar el conjunto de prueba por lo que queramos y ver cómo cambian las puntuaciones. Primero, por longitud, en tokens de la frase inglesa:

```python
encoded = tokenizer.encode_batch(list(test.en))
test["English tokens"] = [len(encoding.ids) for encoding in encoded]
edges = [0, 5, 8, 11, 15, 20, 30, 1000]
test["length"] = pd.cut(test["English tokens"], edges)
by_length = test.groupby("length", observed=True)[[f"COMET {s}" for s in SYSTEMS]].mean()
counts = test.length.value_counts().reindex(by_length.index)

fig, ax = plt.subplots(figsize=(6.4, 3.2))
labels = []
for interval in by_length.index:
    if interval.right == edges[-1]:
        labels.append(f"over {interval.left}")
    else:
        labels.append(f"{interval.left + 1}–{interval.right}")
for system, color in zip(SYSTEMS, [COLORS["enc"], COLORS["dec"], COLORS["data"]]):
    ax.plot(labels, by_length[f"COMET {system}"], marker="o", color=color, label=system)
ax.set_xlabel("length of the English sentence, tokens")
ax.set_ylabel("COMET, mean")
ax.set_title("Long sentences")
ax.legend(fontsize=9)
plt.show()
print("pairs per length:", dict(zip(labels, counts.tolist())))
```

<img class="tfs-output" src="/assets/posts/tfs/04/es/output-10.png" alt="En las frases largas nuestro modelo se derrumba. COMET medio según los tokens de la frase inglesa: opus-mt-en-ru baja despacio, de 0,94 a algo más de 0,8 en las de más de 30 tokens; nuestro modelo empieza muy cerca, por encima de 0,9, y acaba alrededor de 0,4, un poco mejor con búsqueda en haz que con decodificación voraz" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>pairs per length: {&#x27;1–5&#x27;: 3520, &#x27;6–8&#x27;: 15656, &#x27;9–11&#x27;: 10614, &#x27;12–15&#x27;: 4383, &#x27;16–20&#x27;: 1196, &#x27;21–30&#x27;: 576, &#x27;over 30&#x27;: 440}</code></pre>

opus-mt-en-ru empeora despacio a medida que crece la frase. Nuestro modelo queda cerca de él en las cortas y se derrumba en las largas. Se entrenó con Tatoeba, donde las frases largas escasean (en la lección 3 incluso descartamos las más largas), y nunca ha tenido que sostener una de principio a fin.

En el conjunto de prueba hay pocas frases largas, y en el promedio apenas se notan. Por eso mismo hay que desglosar los promedios.

¿Qué aspecto tienen los fallos? Estas son las traducciones de nuestro modelo con la puntuación más baja:

```python
distinct = test.drop_duplicates("en")
worst = distinct.nsmallest(6, "COMET ours, beam")
table(worst[["en", "ours, beam", "COMET ours, beam"]])
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">en</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ours, beam</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET ours, beam</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">AlphaZero is a chess player that developed its creative style solely by playing games against itself.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Дельльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльль</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.16</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">In the starting position of the game, White has the rooks in a1 and h1, the knights in b1 and g1, the bishops in c1 and f1, the queen in d1, and the king in e1. Its eight pawns occupy the second row of the board, from a2 to h2.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Начинаю ставить партию в паузу, у Уайру и в печь в столети и в столочке отры.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Avoid exposure to direct sunlight.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Извия экспортировку экспортивность.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A state that entrusts its protection to mercenaries will sooner or later perish, as did ancient Rome, whose inhabitants only wanted to eat and entertain themselves, and left the protection of their native land to the Germanic tribes. The latter betrayed their employers as soon as it became profitable. A real, strong enemy retreats only when all the inhabitants of the country are ready to stand up against it.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Государство, которое доверие при пристуют ко власти, или времён при при при при при при при при при изучении своих обязательствах стабибибибибиле при при при при при при при при при при при при при при при при при при при</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Australia is now considering removing humpback whales from the endangered species list because of their growing numbers.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Австралия сейчас рассматривает колосс-похимирные шапки с корпуса из-за того, что у неё реализа того, чтобы выбрасывать чисровые чисровые чистые числы из-за того, чтобы вычивать чи</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">White: rook on a1, pawn on b6, king on c8. Black: pawns on a7 and b7, king on a8, bishop on b8. White puts the opponent in zugzwang by playing the rook to a6, after which Black has only two options: take the rook on a6 or move his bishop to any other square on the diagonal b8-h2. In the first case, White advances his pawn from b6 to b7 and checkmates. In the second situation, the white rook takes the black pawn on a7, with the same result.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Бесчастный поломанный паузу, находящийся из бровку, а не полому.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td></tr></tbody></table></div>

Posiciones de ajedrez, un párrafo sobre la antigua Roma, ballenas en la lista de especies amenazadas. Son frases largas o especializadas, muy distintas de las cotidianas de Tatoeba. En algunas el decodificador se atasca y repite una sílaba o una palabra, y eso la búsqueda en haz no lo arregla, porque es el propio modelo el que da a la repetición una probabilidad alta.

Ahora ordenamos las frases por la rareza de sus palabras, porque nuestro modelo ha visto algunas muy poco o nunca. En cada frase de prueba buscamos la palabra inglesa más rara y contamos cuántas veces aparece en nuestros datos de entrenamiento:

```python
path = hf_hub_download("xmarva/tfs-tatoeba-en-ru", "data/train.parquet",
                       repo_type="dataset")
train_en = pd.read_parquet(path, columns=["en"]).en
word_counts = Counter()
for sentence in train_en:
    word_counts.update(re.findall(r"[a-z']+", sentence.lower()))

rarest = []
for sentence in test.en:
    counts_here = [word_counts[w] for w in re.findall(r"[a-z']+", sentence.lower())]
    rarest.append(min(counts_here) if counts_here else 0)
RARITY = ["0", "1–2", "3–9", "10–99", "100–999", "1000+"]
test["rarest word"] = pd.cut(rarest, [-1, 0, 2, 9, 99, 999, 10**9], labels=RARITY)
rows = []
for label, part in test.groupby("rarest word", observed=True):
    rows.append({"rarest word, times in training": label, "pairs": len(part),
                 "COMET ours, beam": part["COMET ours, beam"].mean(),
                 "COMET opus-mt-en-ru": part["COMET opus-mt-en-ru"].mean()})
table(pd.DataFrame(rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">rarest word, times in training</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">pairs</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET ours, beam</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET opus-mt-en-ru</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,617</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.569</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.852</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1–2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,198</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.630</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.879</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3–9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,259</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.727</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.900</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">10–99</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8,884</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.866</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.929</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100–999</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15,357</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.923</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.943</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1000+</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7,070</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.943</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.950</td></tr></tbody></table></div>

<p class="takeaway" markdown="1">Cuando todas las palabras le son familiares, nuestro modelo es casi tan bueno como opus-mt-en-ru, 0,943 frente a 0,950; con una palabra que no ha visto nunca, su COMET cae a 0,569, y el de opus-mt-en-ru, solo a 0,852.</p>

Ante una palabra vista una vez o ninguna, nuestro modelo adivina; opus-mt-en-ru se entrenó con muchísimo más texto.

Y ahora al revés, las frases en las que nuestro modelo supera a opus-mt-en-ru por mayor diferencia:

```python
distinct = test.drop_duplicates("en").copy()
distinct["ours − opus-mt"] = distinct["COMET ours, beam"] - distinct["COMET opus-mt-en-ru"]
ours_higher = (distinct["ours − opus-mt"] > 0).mean()
print(f"ours scores higher on {ours_higher:.0%} of the sentences")
table(distinct.nlargest(6, "ours − opus-mt")[["en", "ours, beam", "opus-mt-en-ru"]])
```

<pre class="tfs-printed" markdown="0"><code>ours scores higher on 25% of the sentences</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">en</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ours, beam</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">opus-mt-en-ru</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I shook my head no.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я покачал головой.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я ударился головой, нет.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">What&#x27;s your name and address?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Как твоё имя и адрес?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Как вас зовут и как вас зовут?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">How often should I get an oil change?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Как часто мне следует поменять масло?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Как часто я должен получать мелочь?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Mary tried to compose herself.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мэри пыталась успокоиться.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мэри пыталась сочинить себя.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">We&#x27;re up to our ears in debt.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы по уши в долгах.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы в долгу перед нашими ушами.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom and I are bosom buddies.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы с Томом приятели.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы с Томом дружим с грудями.</td></tr></tbody></table></div>

Nuestro modelo gana en alrededor de una cuarta parte de las frases, y donde más ventaja saca es en los modismos, que opus-mt-en-ru traduce palabra por palabra. «Tom y yo somos amigos del alma» (*bosom buddies*) se convierte en «somos amigos de los pechos»; «estamos endeudados hasta las cejas» (*up to our ears*), en «estamos en deuda con nuestras orejas»; y Mary, que intentaba serenarse (*compose herself*), acaba intentando «componerse a sí misma», como quien compone una sonata.

Nuestro modelo aprendió esos giros en Tatoeba, donde aparecen una y otra vez. Un modelo pequeño entrenado con los datos adecuados gana, en el terreno de esos datos, a uno mayor entrenado con todo.

## 13. Guardar y publicar
{: id="13-save-and-publish"}

En la lección 5 cambiaremos el modelo, y hará falta un punto de partida que superar. Serán estas traducciones con sus puntuaciones. Las subimos al Hub como un pequeño conjunto de datos, con cada par de prueba, las tres traducciones, el COMET por frase de cada una y la marca de la sección 11, la que señala los pares que opus-mt pudo ver.

```python
COLUMNS = ["en", "ru", *SYSTEMS, *[f"COMET {s}" for s in SYSTEMS], "seen by opus-mt"]
RESULTS_DIR = WORK_DIR / "translations"
RESULTS_DIR.mkdir(exist_ok=True)
test[COLUMNS].to_parquet(RESULTS_DIR / "test.parquet", index=False)

reloaded = pd.read_parquet(RESULTS_DIR / "test.parquet")
assert reloaded["ours, beam"].tolist() == test["ours, beam"].tolist()
print("saved", len(reloaded), "rows:", list(reloaded.columns))
```

<pre class="tfs-printed" markdown="0"><code>saved 36385 rows: [&#x27;en&#x27;, &#x27;ru&#x27;, &#x27;ours, greedy&#x27;, &#x27;ours, beam&#x27;, &#x27;opus-mt-en-ru&#x27;, &#x27;COMET ours, greedy&#x27;, &#x27;COMET ours, beam&#x27;, &#x27;COMET opus-mt-en-ru&#x27;, &#x27;seen by opus-mt&#x27;]</code></pre>

```python
summary = pd.DataFrame(scores).round(3).to_markdown(index=False)
DATA_CARD = f"""---
license: cc-by-2.0
language: [en, ru]
tags: [translation, evaluation, comet]
---
# Translations of the course's English–Russian test set, with COMET scores

Made in lesson 4 of the course "Transformers: from scratch to production":
https://github.com/mlsamurai/transformers-from-scratch

- test pairs: xmarva/tfs-tatoeba-en-ru (the Tatoeba Challenge test set, v2023-09-26)
- "ours, greedy", "ours, beam": xmarva/tfs-transformer-en-ru, greedy and 4 beams
- "opus-mt-en-ru": Helsinki-NLP/opus-mt-en-ru with its 4 beams, normalized
- COMET: Unbabel/wmt22-comet-da, sentence level
- "seen by opus-mt": the pair is in OPUS Tatoeba v20190709 (July 2019)

{summary}

BLEU and chrF are sacreBLEU's defaults (tok 13a, chrF2), one reference per pair.
"""

HUB_USER = os.environ.get("TFS_HUB_USER")
hf_token = env.secret("HF_TOKEN")

if HUB_USER and hf_token and not SMOKE:
    api = HfApi(token=hf_token)
    data_repo = f"{HUB_USER}/tfs-translations-en-ru"
    api.create_repo(data_repo, repo_type="dataset", exist_ok=True)
    api.upload_folder(folder_path=str(RESULTS_DIR), path_in_repo="data", repo_id=data_repo,
                      repo_type="dataset")
    card = DATA_CARD.encode()
    api.upload_file(path_or_fileobj=card, path_in_repo="README.md", repo_id=data_repo,
                    repo_type="dataset")
    print("published", data_repo)
else:
    print("not publishing; lesson 5 downloads the course's copy:")
    print("xmarva/tfs-translations-en-ru")
```

<pre class="tfs-printed" markdown="0"><code>not publishing; lesson 5 downloads the course&#x27;s copy:
xmarva/tfs-translations-en-ru</code></pre>

## Fuentes
{: id="references"}

1. {:#ref-1} Marie, B., Fujita, A., Rubino, R. (2021). [Scientific Credibility of Machine Translation Research: A Meta-Evaluation of 769 Papers](https://aclanthology.org/2021.acl-long.566/). ACL. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Tiedemann, J. (2020). [The Tatoeba Translation Challenge – Realistic Data Sets for Low Resource and Multilingual MT](https://aclanthology.org/2020.wmt-1.139/). WMT. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Papineni, K., Roukos, S., Ward, T., Zhu, W.-J. (2002). [BLEU: a Method for Automatic Evaluation of Machine Translation](https://aclanthology.org/P02-1040/). ACL. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Popović, M. (2015). [chrF: character n-gram F-score for automatic MT evaluation](https://aclanthology.org/W15-3049/). WMT. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Popović, 2017. [aclanthology.org](https://aclanthology.org/W17-4770/). <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Rei, R., Stewart, C., Farinha, A. C., Lavie, A. (2020). [COMET: A Neural Framework for MT Evaluation](https://aclanthology.org/2020.emnlp-main.213/). EMNLP. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Conneau, A. et al. (2020). [Unsupervised Cross-lingual Representation Learning at Scale](https://aclanthology.org/2020.acl-main.747/). ACL. *XLM-R.* <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Martins, A., Astudillo, R. (2016). [From Softmax to Sparsemax](https://arxiv.org/abs/1602.02068). ICML. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Freitag, M. et al. (2021). [Experts, Errors, and Context: A Large-Scale Study of Human Evaluation for Machine Translation](https://aclanthology.org/2021.tacl-1.87/). TACL. *MQM.* <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} Freitag, M. et al. (2022). [Results of WMT22 Metrics Shared Task: Stop Using BLEU – Neural Metrics Are Better and More Robust](https://aclanthology.org/2022.wmt-1.2/). WMT. <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Kocmi, T. et al. (2021). [To Ship or Not to Ship: An Extensive Evaluation of Automatic Metrics for Machine Translation](https://aclanthology.org/2021.wmt-1.57/). WMT. *Exactitud por pares.* <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Koehn, P. (2004). [Statistical Significance Tests for Machine Translation Evaluation](https://aclanthology.org/W04-3250/). EMNLP. *El bootstrap pareado.* <a class="ref-back" href="#cite-12" aria-label="Volver al texto">&#8617;</a>
13. {:#ref-13} Post, M. (2018). [A Call for Clarity in Reporting BLEU Scores](https://aclanthology.org/W18-6319/). WMT. *sacreBLEU y sus firmas.*
14. {:#ref-14} Popović, M. (2016). [chrF deconstructed: β parameters and n-gram weights](https://aclanthology.org/W16-2341/). WMT. *Por qué β = 2.*
15. {:#ref-15} Rei, R. et al. (2022). [COMET-22: Unbabel-IST 2022 Submission for the Metrics Shared Task](https://aclanthology.org/2022.wmt-1.52/). WMT. *El modelo wmt22-comet-da.*
16. {:#ref-16} Kocmi, T. et al. (2024). [Findings of the WMT24 General Machine Translation Shared Task: The LLM Era Is Here but MT Is Not Solved Yet](https://aclanthology.org/2024.wmt-1.1/). WMT.
17. {:#ref-17} Amrhein, C., Sennrich, R. (2022). [Identifying Weaknesses in Machine Translation Metrics Through Minimum Bayes Risk Decoding: A Case Study for COMET](https://aclanthology.org/2022.aacl-main.83/). AACL. *COMET y los nombres propios.*
18. {:#ref-18} Zouhar, V. et al. (2024). [Pitfalls and Outlooks in Using COMET](https://aclanthology.org/2024.wmt-1.121/). WMT.
19. {:#ref-19} Tiedemann, J., Thottingal, S. (2020). [OPUS-MT: Building open translation services for the World](https://aclanthology.org/2020.eamt-1.61/). EAMT.
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformers-from-scratch-03-training/">← Lección 3. Enseñamos a traducir a un Transformer</a> <a href="/blog/2026/transformers-from-scratch-05-llama/">Lección 5. Qué cambió Llama en el Transformer →</a></p>

{% endraw %}
