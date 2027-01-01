---
layout: post
lang: es
permalink: /es/blog/2027/transformers-from-scratch-10-distillation/
title: "Cómo mejorar el traductor con destilación y datos nuevos"
date: 2027-01-01 09:10:00
description: "Un modelo pequeño traduce mejor si sigue entrenándose con las traducciones de uno grande. Lo comprobamos con dos millones de frases y miramos qué errores aprende por el camino."
tags: [transformers-from-scratch, knowledge-distillation, synthetic-data, machine-translation, pytorch]
categories: machine-learning
thumbnail: /assets/posts/tfs/10/es/cover.png
og_image: https://modelsofmind.com/assets/posts/tfs/10/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Transformers desde cero hasta producción</strong> · lección 10 de 10 · <a href="/teaching/transformers-from-scratch/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformers-from-scratch-10-model-distillation">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformers-from-scratch/blob/main/notebooks/colab/10_distillation.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformers-from-scratch">código en GitHub</a></p>

Firefox traduce las páginas web sin enviarlas a ningún sitio. El traductor está en el dispositivo del usuario, y ahí no cabe cualquier modelo. El del inglés al portugués era un archivo de 17 MB cuando Mozilla lo describió en 2022, y había aprendido a traducir de otro 47 veces mayor.

El grande tradujo una cantidad enorme de frases y el pequeño se entrenó con esas traducciones<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Pavlov, E. (2022). Training efficient neural network models for Firefox Translations. Mozilla Hacks. El proceso actual: mozilla/translations.">1</a>]</sup>. (En número de pesos, el grande es solo doce veces mayor. El resto de la diferencia se debe a que cada peso del pequeño se guarda en 8 bits.)

Esto se llama **destilación**. El modelo grande es el **profesor** y el pequeño, el **alumno**.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/es/hero-light.png" width="760" alt="Profesor y alumno de Mozilla, del inglés al portugués, dibujados a escala según el tamaño de sus archivos. El profesor es un cuadrado de 798 megabytes y obtiene 52,5 BLEU; el alumno, un cuadrado pequeño de 17 megabytes que obtiene 50,7. El profesor traduce frases y el alumno aprende de ellas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/es/hero-dark.png" width="760" alt="Profesor y alumno de Mozilla, del inglés al portugués, dibujados a escala según el tamaño de sus archivos. El profesor es un cuadrado de 798 megabytes y obtiene 52,5 BLEU; el alumno, un cuadrado pequeño de 17 megabytes que obtiene 50,7. El profesor traduce frases y el alumno aprende de ellas" loading="lazy">

A nuestro traductor tampoco le vendría mal un profesor. En la lección 5 le cambiamos la arquitectura, en la lección 6 pasamos una hora ajustando sus hiperparámetros, y COMET se movió cada vez unas pocas milésimas.

El modelo sigue teniendo 9,6 millones de pesos. Dele *Carrots are good for the eyesight* (las zanahorias son buenas para la vista) y escribirá «Морковь полезна для землетрясения», o sea, que la zanahoria es buena para el terremoto.

Para mejorar un modelo pequeño se prueba siempre lo mismo: entrenar más tiempo, hacerlo más grande, promediar los últimos checkpoints o usar varios modelos a la vez. También se pueden buscar más datos y, si no los hay, pedir a un modelo mayor que los escriba.

Casi todo eso cuesta horas de GPU, y nadie dice por dónde empezar. Lo probaremos todo con un solo traductor y un solo conjunto de prueba, y veremos cuánto aporta cada cosa.

**Qué vamos a hacer**

1. Dar unas frases al profesor y leer sus traducciones antes de que nadie aprenda de ellas.
2. Averiguar por qué una frase inglesa tiene diecinueve traducciones al ruso y qué pasa cuando tiene una sola.
3. Entrenar el mismo modelo pequeño con pares traducidos por personas, añadir las mismas frases traducidas por el profesor y, después, 1,63 millones de frases nuevas.
4. Escribir la destilación con etiquetas suaves y temperatura, con los tres modelos del curso como profesor.
5. Probar también un ensamble, el promedio de checkpoints y un alumno más grande.
6. Comparar el resultado con su profesor, con NLLB y con Qwen2.5, y medir en una CPU cuánto tardan el alumno y el profesor.
7. Buscar qué aprendió el alumno de su profesor que más le habría valido no aprender.

**Qué hace falta**: una GPU. En Kaggle, *Settings → Accelerator → GPU T4 x2*; en Colab, *Runtime → Change runtime type → T4 GPU*.

Con las dos GPU de Kaggle el notebook tarda una hora y cuarto. En Colab hay una sola; cuente con dos horas. Partimos del modelo de la lección 6, y el notebook descarga todo lo que necesita.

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
import os
import queue
import random
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file, save_file
from tfs import decoding, training
from tfs.comet import Comet
from tfs.modern import Seq2Seq
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.utils import logging as transformers_logging

if importlib.util.find_spec("sacrebleu") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "sacrebleu"])
import sacrebleu

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you train in full
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda" or SMOKE, "This lesson trains several models: switch to a GPU."
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Quién será el profesor
{: id="1-who-will-be-the-teacher"}

Un profesor tiene que traducir mejor que el alumno. Y hay que tener permiso para usarlo.

El nuestro es [opus-mt-en-ru](https://huggingface.co/Helsinki-NLP/opus-mt-en-ru), con el que comparamos nuestro modelo desde la lección 3. Es un Transformer de Helsinki con 77 millones de pesos, entrenado con 51 millones de pares de frases y publicado con la licencia Apache 2.0. Nuestro alumno tiene ocho veces menos pesos y ha leído cien veces menos.

Si su profesor es una API comercial, lea antes las condiciones. [OpenAI](https://openai.com/policies/terms-of-use/), por ejemplo, no deja usar las respuestas de sus modelos para crear otro que compita con ellos.

Así lo hace Mozilla, del primer paso al último ([su documentación](https://github.com/mozilla/translations/blob/main/docs/training/pipeline-steps.md)):

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/es/pipeline-light.png" width="760" alt="El entrenamiento de Mozilla en seis pasos. Limpiar los datos paralelos; entrenar un modelo pequeño en la dirección contraria y retrotraducir con él textos en portugués; entrenar profesores grandes; hacerles traducir los datos paralelos y más texto en inglés; tirar las peores traducciones; entrenar al alumno con el resto y guardar sus pesos en 8 bits" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/es/pipeline-dark.png" width="760" alt="El entrenamiento de Mozilla en seis pasos. Limpiar los datos paralelos; entrenar un modelo pequeño en la dirección contraria y retrotraducir con él textos en portugués; entrenar profesores grandes; hacerles traducir los datos paralelos y más texto en inglés; tirar las peores traducciones; entrenar al alumno con el resto y guardar sus pesos en 8 bits" loading="lazy">

Nuestros pares están limpios desde la lección 1, y al profesor ya lo entrenó alguien. Empezamos, pues, por el paso 4.

A todo lo que escribe el profesor le aplicamos la normalización de la lección 1, para que sus comillas y sus rayas queden como las de nuestros datos:

```python
transformers_logging.disable_progress_bar()
TEACHER = "Helsinki-NLP/opus-mt-en-ru"
teacher_tokenizer = AutoTokenizer.from_pretrained(TEACHER)
teacher = AutoModelForSeq2SeqLM.from_pretrained(TEACHER).to(device).eval()
if device == "cuda":
    teacher = teacher.half()  # 16-bit weights: faster, and the same translations
print("weights:", round(sum(p.numel() for p in teacher.parameters()) / 1e6, 1), "million")

QUOTES = {"«": '"', "»": '"', "„": '"', "“": '"', "”": '"', "‘": "'", "’": "'", "–": "—"}


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    text = "".join([char for char in text if unicodedata.category(char) != "Mn"])
    for fancy, plain in QUOTES.items():
        text = text.replace(fancy, plain)
    text = re.sub(r"\s+-\s+", " — ", text)  # " - " is a dash
    return re.sub(r"\s+", " ", text).strip()


@torch.no_grad()
def ask_teacher(sentences, batch_size=128):
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
    translations = [None] * len(sentences)
    for start in range(0, len(order), batch_size):
        rows = order[start : start + batch_size]  # similar lengths in one batch
        batch = teacher_tokenizer([sentences[i] for i in rows], return_tensors="pt",
                                  padding=True).to(device)
        output = teacher.generate(**batch, num_beams=4, max_new_tokens=128)
        texts = teacher_tokenizer.batch_decode(output, skip_special_tokens=True)
        for i, text in zip(rows, texts):
            translations[i] = normalize(text)
    return translations
```

<pre class="tfs-printed" markdown="0"><code>weights: 76.7 million</code></pre>

Antes de entrenar con las traducciones de otro, lea unas cuantas. Aquí van ocho frases. La última columna explica en inglés qué dice la traducción del profesor, y la escribí a mano.

```python
PROBES = {
    "The train had already left when we got to the station.": "the same",
    "You will understand it when you have children of your own.": "the same",
    "My mother is a doctor and she hates hospitals.": "the same",
    "I missed you at the party.": "I was longing for you at the party",
    "Tom is a bit under the weather.": "Tom is a little below the weather",
    "He has a chip on his shoulder.": "there is a microchip on his shoulder",
    "Let me sleep on it.": "allow me to get some sleep",
    "Queen Elizabeth I passed away in 1603.": "Queen Elizabeth Me died in 1603",
}
written = ask_teacher(list(PROBES))
table(pd.DataFrame({"English": list(PROBES), "the teacher": written,
                    "what it means": list(PROBES.values())}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">the teacher</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">what it means</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The train had already left when we got to the station.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Поезд уже ушел, когда мы приехали на станцию.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the same</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">You will understand it when you have children of your own.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты поймешь это, когда у тебя будут собственные дети.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the same</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">My mother is a doctor and she hates hospitals.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Моя мать — врач, и она ненавидит больницы.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the same</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I missed you at the party.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я скучал по тебе на вечеринке.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I was longing for you at the party</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom is a bit under the weather.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том немного под погодой.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom is a little below the weather</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">He has a chip on his shoulder.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У него чип на плече.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">there is a microchip on his shoulder</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Let me sleep on it.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Позволь мне поспать.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">allow me to get some sleep</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Queen Elizabeth I passed away in 1603.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Королева Елизавета Я умерла в 1603 году.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Queen Elizabeth Me died in 1603</td></tr></tbody></table></div>

Es un buen traductor, y muy literal. Las frases corrientes suelen salirle bien, y casi todas las frases son corrientes.

Los modismos los traduce palabra por palabra. *A chip on his shoulder* se dice de alguien resentido con todo el mundo, y aquí el hombre lleva un chip en el hombro. *Let me sleep on it* es «déjeme consultarlo con la almohada», y el profesor entendió que alguien tiene sueño. Y luego está la reina. El profesor tomó el número de Isabel I por la palabra inglesa *I*, que en ruso es «Я», «yo». Nadie le ha contado que a las reinas se las numera.

Acuérdese de Tom. *Under the weather* significa que no se encuentra bien, y en la traducción está «un poco debajo del clima». Volverá a aparecer al final, cuando lo traduzca el alumno.

También hay que saber si el profesor es rápido, porque va a tener mucho trabajo:

```python
english = pd.read_parquet(hf_hub_download("xmarva/tfs-tatoeba-en-ru", "data/train.parquet",
                                          repo_type="dataset")).en.drop_duplicates()
sample = list(english.sample(40 if SMOKE else 2_000, random_state=SEED))
start = time.perf_counter()
ask_teacher(sample)
speed = len(sample) / (time.perf_counter() - start)
print(f"the teacher translates {speed:.0f} sentences a second")
print(f"two million sentences: {2_000_000 / speed / 3600:.1f} hours")
```

<pre class="tfs-printed" markdown="0"><code>the teacher translates 259 sentences a second
two million sentences: 2.1 hours</code></pre>

Demasiado para una lección. Lo ejecuté antes en Kaggle, con la misma función y los mismos ajustes, y sus traducciones están en el Hub.

Primero tradujo las 360 mil frases inglesas distintas de nuestro conjunto de entrenamiento, que ya habían traducido personas. Después, otros 1,63 millones de [Tatoeba](https://tatoeba.org). Son todas las frases en inglés de hasta 40 palabras que no están en ninguna de nuestras particiones.

Para esas no hizo falta ningún par, bastó con el inglés, y textos en inglés hay de sobra. Eso es lo mejor de la destilación. En un conjunto de entrenamiento normal, una frase inglesa sin traducción no sirve de nada. Aquí el profesor la traduce y ya tenemos un par.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/es/data-light.png" width="760" alt="Las tres partes de los datos de entrenamiento, dibujadas a escala. Las personas tradujeron 508 mil pares. El profesor volvió a traducir las mismas frases inglesas, que son 360 mil, y después 1,63 millones de frases nuevas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/es/data-dark.png" width="760" alt="Las tres partes de los datos de entrenamiento, dibujadas a escala. Las personas tradujeron 508 mil pares. El profesor volvió a traducir las mismas frases inglesas, que son 360 mil, y después 1,63 millones de frases nuevas" loading="lazy">

```python
del teacher  # its translations are all we need from now on
torch.cuda.empty_cache()

tokenizer_path = hf_hub_download("xmarva/tfs-bpe-en-ru-16k", "tokenizer.json")
tokenizer = Tokenizer.from_file(tokenizer_path)


def from_hub(repo, name):
    path = hf_hub_download(repo, f"data/{name}.parquet", repo_type="dataset")
    return pd.read_parquet(path)


PAIRS, TEACHER_DATA = "xmarva/tfs-tatoeba-en-ru", "xmarva/tfs-distillation-en-ru"
people = from_hub(PAIRS, "train")
valid, test = from_hub(PAIRS, "validation"), from_hub(PAIRS, "test")
same = from_hub(TEACHER_DATA, "same_sentences")  # people's English, the teacher's Russian
new = from_hub(TEACHER_DATA, "new_sentences")  # new English, the teacher's Russian

held_out = set(valid.en) | set(test.en)
assert not held_out & set(new.en), "a test sentence among the new ones"
for name, pile in [("people", people), ("same sentences", same), ("new sentences", new)]:
    print(f"{name}: {len(pile):,} pairs")
table(new.sample(6, random_state=SEED))
```

<pre class="tfs-printed" markdown="0"><code>people: 508,093 pairs
same sentences: 359,517 pairs
new sentences: 1,630,968 pairs</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">en</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ru</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">We&#x27;ll talk about it when I get back.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы поговорим об этом, когда я вернусь.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The All Blacks are the best rugby union team in the world.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Все чернокожие — лучшая команда регби в мире.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">That&#x27;s nothing but a lie!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Это не что иное, как ложь!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Please speak Berber.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Пожалуйста, говорите по-берберски.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom apparently enjoys doing that.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Тому, очевидно, нравится это делать.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sami lives in a shelter.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Сами живут в приюте.</td></tr></tbody></table></div>

Son seis pares elegidos al azar. Lea el segundo. Los All Blacks son la selección de rugby de Nueva Zelanda.

Según el profesor, el mejor equipo del mundo son «все чернокожие», todas las personas negras. En el último par, Sami es un nombre, y el profesor leyó «сами», *ellos mismos*.

Nadie va a leer dos millones de pares, pero sí se pueden contar cosas en ellos. Las frases, por ejemplo. Si en inglés hay dos, ¿cuántas quedan en ruso?

```python
TITLES = r"\b(?:Mr|Mrs|Ms|Dr|St)\."


def count_sentences(texts):
    return texts.str.replace(TITLES, "", regex=True).str.count(r"[.!?…]+(?=[\"')\s]|$)")


rows = []
for name, pile in [("people", people), ("same sentences", same), ("new sentences", new)]:
    in_english, in_russian = count_sentences(pile.en), count_sentences(pile.ru)
    two_or_more = in_english > 1
    fewer = two_or_more & (in_russian < in_english)
    short = fewer & (pile.ru.str.len() < 0.65 * pile.en.str.len())
    rows.append({"pile": name, "pairs with 2 sentences or more": two_or_more.sum(),
                 "fewer in Russian": fewer.sum() / two_or_more.sum(),
                 "fewer, and a third shorter": short.sum() / two_or_more.sum()})
display(table(pd.DataFrame(rows), digits=2))
table(same[count_sentences(same.ru) < count_sentences(same.en)].sample(6, random_state=0))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">pile</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">pairs with 2 sentences or more</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">fewer in Russian</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">fewer, and a third shorter</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7,481</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.09</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">same sentences</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5,853</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.19</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">new sentences</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40,501</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td></tr></tbody></table></div>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">en</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ru</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">There is no time. Your sword is enough.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Времени нет, достаточно твоего меча.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">We&#x27;re going to the beach. Are you coming?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы едем на пляж.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Everything artificial that breaks the laws of nature dies sooner or later anyway. Only nature&#x27;s creations can be eternal.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Всё искусственное, что нарушает законы природы, рано или поздно умирает, только творение природы может быть вечным.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Relax. He&#x27;s just teasing you.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Расслабься, он просто дразнит тебя.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">No news is good news. If you haven&#x27;t heard from your son it&#x27;s because he&#x27;s doing well.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Если вы не слышали о сыне, то это потому, что у него все хорошо.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">He is ill. That is why he is not here.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Он болен, поэтому его здесь нет.</td></tr></tbody></table></div>

Las personas conservan todas las frases nueve de cada diez veces. El profesor escribe menos en dos de cada tres casos. La mayoría de las veces las une con una coma, como en el primer ejemplo, y en ruso eso es normal.

Pero mire el segundo. El inglés termina con *Are you coming?*, «¿Viene con nosotros?», y el ruso dice solo «Мы едем на пляж», que vamos a la playa. En el quinto ha desaparecido *No news is good news*, eso de que la falta de noticias es buena noticia.

Cuando la traducción es, además, un tercio más corta que el inglés, lo habitual es que se haya perdido algo. Eso pasa en uno de cada cinco pares de dos frases o más.

En los dos millones de pares, los que tienen menos frases en ruso que en inglés son uno de cada sesenta, y eso contando las comas inofensivas. ¿Merece la pena tirarlos? Yo tampoco lo sabía, así que un alumno recibirá los datos sin ellos:

```python
def lost_a_sentence(pile):
    return count_sentences(pile.ru) < count_sentences(pile.en)


thrown_out = lost_a_sentence(same).sum() + lost_a_sentence(new).sum()
print(f"thrown out: {thrown_out:,} pairs of {len(same) + len(new):,}")
```

<pre class="tfs-printed" markdown="0"><code>thrown out: 31,263 pairs of 1,990,485</code></pre>

## 2. Diecinueve traducciones o una
{: id="2-nineteen-translations-or-one"}

En el conjunto de entrenamiento, *You did that on purpose* («lo hiciste a propósito») aparece diecinueve veces, con diecinueve traducciones distintas:

```python
SENTENCE = "You did that on purpose."
theirs = list(people[people.en == SENTENCE].ru)
print(f"people, {len(theirs)} times:")
for translation in theirs:
    print("   ", translation)
print("the teacher:")
print("   ", same[same.en == SENTENCE].ru.iloc[0])
```

<pre class="tfs-printed" markdown="0"><code>people, 19 times:
    Ты это нарочно сделал.
    Ты сделал это специально.
    Вы сделали это нарочно.
    Ты сделала это нарочно.
    Ты сделал это нарочно.
    Вы сделали это намеренно.
    Ты сделал это намеренно.
    Ты сделала это намеренно.
    Ты сделала это специально.
    Вы сделали это специально.
    Ты нарочно это сделал.
    Вы нарочно это сделали.
    Ты специально это сделал.
    Вы специально это сделали.
    Вы это нарочно сделали.
    Ты нарочно это сделала.
    Ты специально это сделала.
    Ты это специально сделала.
    Вы это специально сделали.
the teacher:
    Ты сделал это нарочно.</code></pre>

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/es/modes-light.png" width="760" alt="Una frase inglesa y sus traducciones. En Tatoeba la gente tradujo «You did that on purpose» al ruso de diecinueve maneras: de tú o de usted, a un hombre o a una mujer, con tres palabras distintas para «a propósito». El profesor escribe siempre la misma" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/es/modes-dark.png" width="760" alt="Una frase inglesa y sus traducciones. En Tatoeba la gente tradujo «You did that on purpose» al ruso de diecinueve maneras: de tú o de usted, a un hombre o a una mujer, con tres palabras distintas para «a propósito». El profesor escribe siempre la misma" loading="lazy">

Las diecinueve son correctas. El inglés no dice si se habla de «tú» o de «usted», con uno o con varios, con un hombre o con una mujer. El ruso obliga a elegir, porque hasta el verbo en pasado tiene género.

La gente apuntó todas las versiones, y durante el entrenamiento nuestro modelo ve la misma frase inglesa unas veces con una traducción y otras veces con otra. Lo mejor que puede hacer es dar un poco de probabilidad a cada una.

El profesor escribe solo la que le parece más probable, o sea, siempre la misma.

```python
versions = people.groupby("en").ru.nunique()
ambiguous = versions[versions > 1].index
share = people.en.isin(ambiguous).mean()
print(f"English sentences with several translations: {len(ambiguous) / len(versions):.0%}")
print(f"training pairs that belong to them: {share:.0%}")

FRIEND = r"\b(?:ты|тебя|тебе|тобой|тво[йяеёи]|твоего|твоей|твоих|твоим|твою)\b"
STRANGER = r"\b(?:вы|вас|вам|вами|ваш[аеи]?|вашего|вашей|ваших|вашим|вашу)\b"


def friendly(texts):  # of the sentences that say "you", the share that say it to a friend
    texts = pd.Series(list(texts))
    to_friend = texts.str.contains(FRIEND, case=False).sum()
    to_stranger = texts.str.contains(STRANGER, case=False).sum()
    return to_friend / max(1, to_friend + to_stranger)


print('"you" said as to a friend:')
print(f"people {friendly(people.ru):.0%}, the teacher {friendly(same.ru):.0%}")
```

<pre class="tfs-printed" markdown="0"><code>English sentences with several translations: 28%
training pairs that belong to them: 49%
&quot;you&quot; said as to a friend:
people 57%, the teacher 84%</code></pre>

La mitad de nuestros pares de entrenamiento son de frases como esta. Lo que hace con ellas el profesor se ve en la última línea.

La gente escribe «ты», que es «tú», un poco más a menudo que «вы», que vale para «usted» y para «ustedes». El profesor tutea a casi todo el mundo.

¿Es mejor una traducción que diecinueve? Para un modelo pequeño hay un buen argumento a favor.

Yoon Kim y Alexander Rush propusieron en 2016 esta forma de destilar traductores. Sospechaban que así el alumno deja de gastar sus pocos parámetros en todas las traducciones posibles y puede dedicarlos a una buena<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Kim, Y., Rush, A. M. (2016). Sequence-Level Knowledge Distillation. EMNLP. Training a translator on a bigger translator&#x27;s output.">2</a>]</sup>. Su modelo pequeño traducía casi tan bien como el grande, y sin búsqueda en haz.

No todos están de acuerdo con esa explicación. Mitchell Gordon y Kevin Duh comprobaron más tarde si la mejora se debe simplemente a que los datos se vuelven más fáciles. En su caso les pareció poco probable, y propusieron otra causa: las frases del profesor funcionan como datos adicionales<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: Gordon, M. A., Duh, K. (2019). Explaining Sequence-Level Knowledge Distillation as Data-Augmentation for Neural Machine Translation.">3</a>]</sup>.

Podemos comprobar las dos. Si lo que ayuda es la sencillez, un alumno que lea *solo* las traducciones del profesor debería superar a otro que lea las que hicieron personas de las mismas frases. Si lo que ayuda es la cantidad, las traducciones del profesor deberían servir sumadas a las humanas, y las frases nuevas, todavía más.

## 3. El mismo alumno con datos distintos
{: id="3-same-student-different-data"}

Solo se puede comparar a quienes empiezan igual. Cada alumno es al principio una copia del modelo de la lección 6, da el mismo número de pasos con la misma tasa de aprendizaje y se evalúa con el mismo conjunto de prueba.

Cuatro se diferencian solo en los datos. El quinto lee los mismos pares que el primero y aprende de ellos de otra manera, la de la sección 4.

Uno está ahí solo para comparar. Recibe únicamente los pares traducidos por personas, que ya ha leído veinte veces. Lo que gane se lo deberá a los pasos de más, y los otros tienen que superarlo.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/es/plan-light.png" width="760" alt="El plan de la lección. Cinco alumnos empiezan como copias del modelo de la lección 6 y dan 8000 pasos cada uno. Uno vuelve a leer los pares traducidos por personas; otro lee también las mismas frases traducidas por el profesor; otro lee todo eso y 1,63 millones de frases nuevas; otro lee lo mismo sin los pares que perdieron una frase; el último lee los pares traducidos por personas y aprende las probabilidades de los tres modelos del curso. Todos se evalúan con el mismo conjunto de prueba" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/es/plan-dark.png" width="760" alt="El plan de la lección. Cinco alumnos empiezan como copias del modelo de la lección 6 y dan 8000 pasos cada uno. Uno vuelve a leer los pares traducidos por personas; otro lee también las mismas frases traducidas por el profesor; otro lee todo eso y 1,63 millones de frases nuevas; otro lee lo mismo sin los pares que perdieron una frase; el último lee los pares traducidos por personas y aprende las probabilidades de los tres modelos del curso. Todos se evalúan con el mismo conjunto de prueba" loading="lazy">

En las tablas verá estos nombres:

- *people* lee solo los pares traducidos por personas;
- *people + teacher* lee también las mismas frases traducidas por el profesor;
- *+ new sentences* recibe, además, 1,63 millones de frases nuevas;
- *+ new, checked* recibe lo mismo sin los pares que perdieron una frase;
- *soft targets* lee los pares traducidos por personas y ve las probabilidades de tres modelos.

Los lotes son como los de la lección 6. Con dos millones y medio de frases, el tokenizador tarda un minuto o dos:

```python
VOCAB_SIZE = tokenizer.get_vocab_size()
PAD = tokenizer.token_to_id("<pad>")
BOS = tokenizer.token_to_id("<bos>")
EOS = tokenizer.token_to_id("<eos>")
BATCH_TOKENS = 6_000
if SMOKE:
    BATCH_TOKENS = 600
    people, same, new = people.head(300), same.head(300), new.head(300)
    valid, test = valid.head(60), test.head(60)


def encode_pile(pile):
    pairs = []
    english = tokenizer.encode_batch(list(pile.en))
    russian = tokenizer.encode_batch(list(pile.ru))
    for en, ru in zip(english, russian):
        if len(en.ids) <= 64 and 0 < len(ru.ids) < 64:
            pairs.append((en.ids, ru.ids))
    return pairs


def make_batches(pairs):
    src, tgt = [pair[0] for pair in pairs], [pair[1] for pair in pairs]
    return training.make_batches(src, tgt, range(len(pairs)), BATCH_TOKENS,
                                 pad_id=PAD, bos_id=BOS, eos_id=EOS)


by_people = encode_pile(people)
same_whole = encode_pile(same[~lost_a_sentence(same)])
same_lost = encode_pile(same[lost_a_sentence(same)])
new_whole = encode_pile(new[~lost_a_sentence(new)])
new_lost = encode_pile(new[lost_a_sentence(new)])
by_teacher = same_whole + same_lost
valid_batches = make_batches(encode_pile(valid))
DATA = {
    "people": make_batches(by_people),
    "people + teacher": make_batches(by_people + by_teacher),
    "+ new sentences": make_batches(by_people + by_teacher + new_whole + new_lost),
    "+ new, checked": make_batches(by_people + same_whole + new_whole),
}
for name, batches in DATA.items():
    print(f"{name}: {len(batches):,} batches")
```

<pre class="tfs-printed" markdown="0"><code>people: 814 batches
people + teacher: 1,397 batches
+ new sentences: 4,710 batches
+ new, checked: 4,590 batches</code></pre>

Kaggle da dos GPU, y un notebook usa solo una mientras no se le diga otra cosa. El nuestro entrena a un alumno en cada una. En Colab hay una sola, y los mismos trabajos se ejecutan uno tras otro.

```python
if device == "cuda":
    GPUS = [f"cuda:{k}" for k in range(torch.cuda.device_count())]
else:
    GPUS = ["cpu"]
free_gpus = queue.Queue()
for gpu in GPUS:
    free_gpus.put(gpu)


def with_a_gpu(job):  # a job is a function of one argument, the GPU it may use
    gpu = free_gpus.get()
    try:
        return job(gpu)
    finally:
        free_gpus.put(gpu)


def run_all(jobs):
    with ThreadPoolExecutor(len(GPUS)) as pool:
        return list(pool.map(with_a_gpu, jobs))
```

Los modelos del curso están en el Hub, cada uno con la configuración con la que se construyó. El de la lección 3 es anterior a `tfs.modern` y no tiene `setup` en su archivo, así que le ponemos el diseño de 2017:

```python
DESIGN_2017 = {"norm": "post", "ffn": "relu", "pos": "sinusoidal"}


def course_model(name, gpu):
    repo = f"xmarva/{name}"
    with open(hf_hub_download(repo, "config.json")) as f:
        config = json.load(f)
    config.setdefault("setup", DESIGN_2017)
    model = Seq2Seq(**config).to(gpu).eval()
    model.load_state_dict(load_file(hf_hub_download(repo, "model.safetensors"), device=gpu))
    return model
```

La tasa de aprendizaje sube durante doscientos pasos, porque el modelo ya está entrenado y un primer paso demasiado grande podría estropearlo. Después baja en línea recta hasta cero. Lo demás es el bucle de la lección 3.

```python
START = "tfs-transformer-en-ru-tuned"  # lesson 6's model
STEPS = 8 if SMOKE else 8_000
WARMUP, PEAK = max(1, STEPS // 40), 1e-3
LOOKS = 2 if SMOKE else 8  # how often we stop and measure the validation loss


def learning_rate(step):
    if step < WARMUP:
        return PEAK * step / WARMUP
    return PEAK * (STEPS - step) / (STEPS - WARMUP)


histories, checkpoints = {}, {}


def train_student(name, batches, gpu, loss=None):
    start = time.perf_counter()
    student = course_model(START, gpu)
    optimizer, rng = training.adam(student), random.Random(SEED)
    history, last = [], []
    for look in range(LOOKS):
        training.train_steps(student, optimizer, batches, learning_rate, STEPS // LOOKS,
                             pad_id=PAD, first_step=look * (STEPS // LOOKS) + 1,
                             label_smoothing=0.09,  # lesson 6's value
                             device=gpu, loss=loss, rng=rng)
        measured = training.validation_loss(student, valid_batches, pad_id=PAD, device=gpu)
        history.append({"step": (look + 1) * (STEPS // LOOKS), "validation loss": measured})
        last.append({k: v.detach().cpu().clone() for k, v in student.state_dict().items()})
    histories[name] = history
    checkpoints[name] = last[-4:]  # the last four stops, for section 6
    print(f"{name}: {(time.perf_counter() - start) / 60:.0f} minutes")
    return student.eval()
```

## 4. Etiquetas suaves
{: id="4-soft-targets"}

Hasta ahora el profesor le ha dicho al alumno una sola cosa, la frase que escribiría él. Pero sabe más. En cada posición tiene una probabilidad para cada token de su vocabulario, y en la frase terminada queda solo el más probable.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/es/targets-light.png" width="760" alt="Qué se le dice al alumno sobre la palabra que sigue a «Ты сделал это», de cuatro maneras. La traducción de una persona da toda la probabilidad a una palabra. El suavizado de etiquetas le quita una décima parte y la reparte entre todos los tokens. Los tres modelos dan el 52, el 21 y el 20 por ciento a las tres palabras que significan «a propósito». Con temperatura 2 esas tres se quedan con el 6 por ciento, y el 94 va a los otros 15 997 tokens" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/es/targets-dark.png" width="760" alt="Qué se le dice al alumno sobre la palabra que sigue a «Ты сделал это», de cuatro maneras. La traducción de una persona da toda la probabilidad a una palabra. El suavizado de etiquetas le quita una décima parte y la reparte entre todos los tokens. Los tres modelos dan el 52, el 21 y el 20 por ciento a las tres palabras que significan «a propósito». Con temperatura 2 esas tres se quedan con el 6 por ciento, y el 94 va a los otros 15 997 tokens" loading="lazy">

La traducción de una persona dice «нарочно» («a propósito»), y todas las demás palabras están igual de mal. En la lección 3 lo corregimos un poco con el suavizado de etiquetas, que quita una décima parte de la probabilidad y la reparte entre todas, de modo que *sopa* recibe lo mismo que *adrede*.

Las probabilidades de un modelo son más sensatas. Con ellas el alumno ve qué errores son casi un acierto.

Esta clase de destilación es anterior. Geoffrey Hinton, Oriol Vinyals y Jeff Dean la describieron en 2015 con la foto de un BMW. Un buen modelo que ve esa foto da a «camión de la basura» una probabilidad muy pequeña, pero aun así muchas veces mayor que a «zanahoria»<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: Hinton, G., Vinyals, O., Dean, J. (2015). Distilling the Knowledge in a Neural Network. Las etiquetas suaves y la temperatura.">4</a>]</sup>.

Lo interesante son justo las probabilidades de las respuestas incorrectas. A todas las probabilidades juntas las llamaron **etiquetas suaves** (soft targets).

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/es/two-ways-light.png" width="760" alt="Dos maneras de destilar un traductor. A nivel de secuencia, el profesor lee inglés y escribe una frase rusa entera, y el alumno aprende de ella como de una traducción humana. A nivel de palabra, profesor y alumno leen el mismo par, y en cada posición el alumno se ajusta a las probabilidades del profesor para los 16 000 tokens, así que los dos necesitan el mismo vocabulario" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/es/two-ways-dark.png" width="760" alt="Dos maneras de destilar un traductor. A nivel de secuencia, el profesor lee inglés y escribe una frase rusa entera, y el alumno aprende de ella como de una traducción humana. A nivel de palabra, profesor y alumno leen el mismo par, y en cada posición el alumno se ajusta a las probabilidades del profesor para los 16 000 tokens, así que los dos necesitan el mismo vocabulario" loading="lazy">

En traducción las dos clases tienen nombre. Aprender de las frases del profesor es la **destilación a nivel de secuencia** (sequence-level), y aprender de sus probabilidades, la **destilación a nivel de palabra** (word-level).

La segunda tiene una condición: en cada posición, profesor y alumno tienen que hablar del mismo token. opus-mt corta el ruso a su manera, con un vocabulario de 62 518 tokens, y el nuestro tiene 16 000. Sus probabilidades no nos sirven.

Pero tenemos tres modelos con nuestros tokens, los de las lecciones 3, 5 y 6. Juntos traducen mejor que cualquiera de ellos por separado, como veremos en la sección 6. Ellos serán el profesor.

**La pérdida.** El profesor da a cada token $$k$$ del vocabulario $$V$$ una puntuación $$z^*_k$$, y el alumno le da la suya, $$z_k$$. Las dos se convierten en probabilidades con un softmax, y antes se dividen por la misma **temperatura** $$T$$:

$$q_k = \frac{\exp(z^*_k / T)}{\sum_{j \in V} \exp(z^*_j / T)}$$

$$p_k = \frac{\exp(z_k / T)}{\sum_{j \in V} \exp(z_j / T)}$$

Con $$T = 1$$ son las probabilidades de siempre. Una temperatura más alta las acerca entre sí, y las pequeñas empiezan a contar. El alumno se entrena con la entropía cruzada entre unas y otras:

$$\mathcal{L} = -T^2 \sum_{k \in V} q_k \log p_k$$

Con una traducción humana, $$q$$ vale uno en el token correcto y cero en los demás, y de la suma queda un solo término. Es la entropía cruzada que usamos desde la lección 3. El factor $$T^2$$ compensa que los gradientes se reduzcan, más o menos como $$1/T^2$$, cuando las puntuaciones se dividen por $$T$$. Hinton lo necesitaba porque tenía una segunda pérdida, sobre las respuestas correctas, y quería que la proporción entre las dos no cambiara con la temperatura. Nosotros tenemos una sola y nos da casi igual, pero le hará falta en cuanto añada la segunda.

Comprobemos lo de la traducción humana con cinco puntuaciones inventadas y un profesor tan seguro como una persona:

```python
def soft_cross_entropy(z_student, z_teacher, T):
    q = (z_teacher / T).softmax(dim=-1)
    log_p = (z_student / T).log_softmax(dim=-1)
    return -(q * log_p).sum(dim=-1) * T * T


z_student = torch.tensor([1.0, 2.0, 0.5, 0.3, 0.0])
certain = torch.tensor([100.0, 0.0, 0.0, 0.0, 0.0])
ordinary = F.cross_entropy(z_student[None], torch.tensor([0]))
print("the ordinary cross-entropy:", round(ordinary.item(), 4))
ours = soft_cross_entropy(z_student, certain, T=1)
print("with the certain teacher:  ", round(ours.item(), 4))
assert torch.isclose(ours, ordinary)
```

<pre class="tfs-printed" markdown="0"><code>the ordinary cross-entropy: 1.6466
with the certain teacher:   1.6466</code></pre>

Y ahora, el profesor de verdad. Los tres modelos traducen juntos, y en cada paso se promedian sus probabilidades. Por fuera esta clase parece un solo modelo, de modo que la decodificación de la lección 3 y la pérdida de esta lección funcionan con ella sin cambios:

```python
class Ensemble(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def encode(self, src):  # the three memories side by side in one tensor
        return torch.cat([model.encode(src) for model in self.models], dim=-1)

    def decode(self, tgt, memory, src):
        total = 0
        for model, part in zip(self.models, memory.chunk(len(self.models), dim=-1)):
            total = total + model.decode(tgt, part, src).float().softmax(dim=-1)
        # logarithms of probabilities can stand in for scores: a softmax turns them back
        return (total / len(self.models)).clamp_min(1e-9).log()

    def forward(self, src, tgt):
        return self.decode(tgt, self.encode(src), src)


COURSE = ["tfs-transformer-en-ru",  # lesson 3
          "tfs-transformer-en-ru-llama",  # lesson 5
          "tfs-transformer-en-ru-tuned"]  # lesson 6


def three_models(gpu):
    return Ensemble([course_model(name, gpu) for name in COURSE]).eval()


together = three_models(GPUS[0])
src = torch.tensor([tokenizer.encode(SENTENCE).ids], device=GPUS[0])
tgt = torch.tensor([[BOS] + tokenizer.encode("Ты сделал это").ids], device=GPUS[0])
with torch.no_grad():
    z = together(src, tgt)[0, -1]  # what comes after «Ты сделал это»
best = z.topk(3).indices
rows = {"next token": [tokenizer.decode([i]) for i in best.tolist()] + ["all the others"]}
for T in [1, 2, 4]:
    q = (z / T).softmax(dim=-1)
    rows[f"T = {T}"] = q[best].tolist() + [1 - q[best].sum().item()]
table(pd.DataFrame(rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">next token</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">T = 1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">T = 2</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">T = 4</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">нарочно</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.521</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.026</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.001</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">намер</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.209</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.016</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.001</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">специально</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.197</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.016</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.001</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all the others</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.073</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.942</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.996</td></tr></tbody></table></div>

Con $$T = 1$$ da gusto leer al profesor. Hay tres maneras de decir *a propósito*, la más probable primero, y un siete por ciento para el resto del idioma. (Una de ellas es solo «намер», el primer token de «намеренно».) Con una sola traducción el alumno no se habría enterado de eso.

Con $$T = 2$$ se acabó. El noventa y cuatro por ciento de la probabilidad es ahora de tokens que aquí no tienen nada que hacer. A cada uno le toca poquísimo, pero son dieciséis mil, y nuestros modelos, como aprendieron con suavizado de etiquetas, no dan un cero a nadie.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

Una temperatura que funciona en un artículo puede echar a perder a su profesor. El alumno de Hinton en MNIST aprendió con $$T = 20$$, pero solo elegía entre diez cifras. Su modelo de voz tenía 14 000 salidas, y lo mejor fue $$T = 2$$. Antes de copiar una temperatura, mire adónde va la probabilidad.
</div>

Nos quedamos con $$T = 1$$. Kim y Rush llegaron a lo mismo después de probar 1; 1,5 y 2.

¿Conviene entrenar al futuro profesor con suavizado de etiquetas? A los tres nuestros los entrenamos así. Rafael Müller, Simon Kornblith y Geoffrey Hinton vieron que esos profesores enseñan peor. El suavizado borra justo las pequeñas diferencias entre respuestas incorrectas de las que el alumno podría aprender<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Müller, R., Kornblith, S., Hinton, G. (2019). When Does Label Smoothing Help? NeurIPS. Y cuándo el suavizado de etiquetas estorba a la destilación.">5</a>]</sup>.

Lo probaron con imágenes. Dos años después otro grupo lo probó también en traducción y no vio ningún daño<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Shen, Z., Liu, Z., Xu, D., Chen, Z., Cheng, K.-T., Savvides, M. (2021). Is Label Smoothing Truly Incompatible with Knowledge Distillation: An Empirical Study. ICLR.">6</a>]</sup>. Si algún día entrena un modelo para destilarlo, pruebe las dos cosas.

## 5. Entrenamos a los cinco alumnos
{: id="5-training-the-five-students"}

Cuatro de los cinco aprenden de frases, y eso `train_student` ya lo sabe hacer. El quinto necesita su propia pérdida, la fórmula de antes promediada sobre los tokens reales:

```python
def learn_from_sentences(name):
    return lambda gpu: train_student(name, DATA[name], gpu)


def learn_from_probabilities(gpu):
    teachers = three_models(gpu)

    def loss(student, batch):
        src, tgt_in, tgt_out = [t.to(gpu) for t in batch]
        z_student = student(src, tgt_in).float()
        with torch.no_grad():
            z_teachers = teachers(src, tgt_in)
        real = tgt_out != PAD
        return soft_cross_entropy(z_student[real], z_teachers[real], T=1).mean()

    return train_student("soft targets", DATA["people"], gpu, loss)


start = time.perf_counter()
NAMES = ["people", "people + teacher", "+ new sentences", "+ new, checked"]
# the longest job goes first, so that no GPU stands idle at the end
jobs = [learn_from_probabilities] + [learn_from_sentences(name) for name in NAMES]
students = dict(zip(["soft targets", *NAMES], run_all(jobs)))
print(f"{len(jobs)} students in {(time.perf_counter() - start) / 60:.0f} minutes")
```

<pre class="tfs-printed" markdown="0"><code>people: 11 minutes
people + teacher: 12 minutes
soft targets: 27 minutes
+ new sentences: 11 minutes
+ new, checked: 11 minutes
5 students in 38 minutes</code></pre>

```python
STYLE = {"people": COLORS["data"], "people + teacher": COLORS["enc"],
         "+ new sentences": COLORS["muted"], "+ new, checked": COLORS["dec"],
         "soft targets": COLORS["att"]}
fig, ax = plt.subplots(figsize=(8, 3.4))
for name, history in histories.items():
    curve = pd.DataFrame(history)
    ax.plot(curve.step, curve["validation loss"], marker="o", ms=4,
            color=STYLE[name], label=name)
ax.set_xlabel("training step")
ax.set_ylabel("validation loss")
ax.set_title("Loss on pairs translated by people")
ax.legend()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/10/es/output-01.png" alt="La pérdida de los cinco alumnos en pares traducidos por personas. La del alumno de las etiquetas suaves es la más baja desde la primera medición hasta la última, y las de los dos alumnos con frases nuevas son las más altas" loading="lazy">

Esta pérdida se mide en pares traducidos por personas, y según ella el mejor es el alumno de las etiquetas suaves. Con los 1,63 millones de frases nuevas parece que hayamos gastado GPU para nada. Si solo tuviera este gráfico, publicaría al alumno de los tres modelos y me olvidaría de los demás.

Pues que traduzcan el conjunto de prueba.

```python
comet = Comet(GPUS[0])
sentences = list(dict.fromkeys(test.en))
outputs, scores = {}, {}


def score(name, translations):
    outputs[name] = dict(zip(sentences, translations))
    written = test.en.map(outputs[name])
    test[f"COMET {name}"] = comet.score(test.en, written, test.ru)
    scores[name] = {"COMET": test[f"COMET {name}"].mean(),
                    "BLEU": sacrebleu.corpus_bleu(list(written), [list(test.ru)]).score,
                    "chrF": sacrebleu.corpus_chrf(list(written), [list(test.ru)]).score}


def translate_with(model):
    return lambda gpu: decoding.beam_search(model.to(gpu), tokenizer, sentences)


contestants = {"lesson 6": course_model(START, GPUS[0]), **students}
jobs = [translate_with(model) for model in contestants.values()]
for name, translations in zip(contestants, run_all(jobs)):
    score(name, translations)
results = pd.DataFrame(scores).T.rename_axis("student").reset_index()
table(results, digits=4)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">student</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8847</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.1760</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.3722</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">soft targets</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8919</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.2219</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.2990</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8915</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.3883</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.2753</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people + teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8979</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.0502</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.3731</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ new sentences</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9072</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41.8719</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.3314</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ new, checked</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9078</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.4864</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.8968</td></tr></tbody></table></div>

COMET los ordena de otra manera. El alumno con la mejor pérdida no ganó casi nada frente al que siguió leyendo los pares traducidos por personas.

Las frases que ya conocía, traducidas por el profesor, aportaron un poco más. Y las nuevas, que según la pérdida no servían para nada, fueron las que más ayudaron, +0,023 respecto a la lección 6. Allí, una hora de ajuste había dado +0,002.

Entre *people* y *+ new sentences* hay 0,016 de diferencia. ¿Es mucho? Tom Kocmi y sus colegas compararon COMET con el juicio de personas en miles de pares de sistemas.

Cuando dos sistemas se llevaban 0,0094, las personas coincidían con COMET alrededor del 90% de las veces<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Kocmi, T., Zouhar, V., Federmann, C., Post, M. (2024). Navigating the Metrics Maze: Reconciling Score Magnitudes and Accuracies. ACL.">7</a>]</sup>.

La pérdida se equivocó porque mide lo bien que el alumno predice lo que escribió una *persona*, y el alumno de las frases nuevas ha aprendido a escribir como opus-mt.

Donde la persona puso «вы», el alumno espera «ты». La pérdida sube aunque la traducción sea correcta. A BLEU le pasa algo parecido, porque cuenta las palabras en común con la traducción de una sola persona, y tampoco pone en cabeza a nuestro mejor alumno.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

No elija entre alumnos destilados por su pérdida en traducciones humanas. Les ha enseñado usted a escribir de otra manera.
</div>

Volvamos a la sección 2. Ayudaron las frases repetidas y, más todavía, las nuevas. Parece que aquí Gordon y Duh tienen razón y que un profesor sirve sobre todo para tener más datos.

Queda por saber si la sencillez ayuda por sí sola. Para eso hace falta un alumno que lea solo al profesor, y está en la sección siguiente.

### Lo que la media no muestra
{: id="what-the-average-doesnt-show"}

Los dos mejores están casi empatados. Uno de ellos nunca vio los 31 mil pares en los que faltaba una frase. Repitamos la cuenta de la sección 1, ahora con las traducciones del conjunto de prueba:

```python
opus = from_hub("xmarva/tfs-translations-en-ru", "test")  # lesson 4 translated the test set
by_opus = dict(zip(opus.en, opus["opus-mt-en-ru"]))
two_or_more = count_sentences(test.en) > 1
written = {"people": test.ru, "the teacher": test.en.map(by_opus),
           "lesson 6's model": test.en.map(outputs["lesson 6"])}
for name in ["people", "+ new sentences", "+ new, checked"]:
    written[f"student: {name}"] = test.en.map(outputs[name])
rows = []
for name, translations in written.items():
    fewer = count_sentences(translations) < count_sentences(test.en)
    rows.append({"translator": name, "fewer sentences": fewer[two_or_more].mean()})
print(f"pairs with two English sentences or more: {two_or_more.sum():,} of {len(test):,}")
display(table(pd.DataFrame(rows), digits=2))

TWO = ["Who are you? What do you want?", "Can you believe it? We're in Germany!",
       "I don't have much. How about you?"]
rows = {"English": TWO}
for name in ["+ new sentences", "+ new, checked"]:
    rows[name] = decoding.beam_search(students[name], tokenizer, TWO)
table(pd.DataFrame(rows))
```

<pre class="tfs-printed" markdown="0"><code>pairs with two English sentences or more: 1,146 of 36,385</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">translator</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">fewer sentences</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.11</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.64</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6&#x27;s model</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">student: people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">student: + new sentences</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.72</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">student: + new, checked</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.11</td></tr></tbody></table></div>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">+ new sentences</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">+ new, checked</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Who are you? What do you want?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Кто ты такой?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Кто ты такой? Чего ты хочешь?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Can you believe it? We&#x27;re in Germany!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Можешь в это поверить?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты можешь в это поверить? Мы в Германии!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I don&#x27;t have much. How about you?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У меня мало.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У меня мало. Как насчет тебя?</td></tr></tbody></table></div>

El modelo de la lección 6 escribía menos frases de las que recibía en uno de cada cinco casos. Después de dos millones de pares del profesor, al alumno le pasa en siete de cada diez, algo más que al propio profesor. Y al que aprendió de los datos revisados le pasa tan pocas veces como a las personas.

Dele a *+ new sentences* las preguntas *Who are you? What do you want?* («¿quién es usted?» y «¿qué quiere?») y traducirá la primera y se olvidará de la segunda.

Bastó con un par de cada sesenta. Casi todos los pares tienen una sola frase, y con ellos no se aprende qué hacer cuando hay una segunda.

De los que tienen dos o más, dos tercios salieron con menos frases en ruso. Unas veces las había unido una coma inofensiva y otras faltaba una, y el alumno no podía distinguir un caso del otro. Se arregló con una sola expresión regular.

COMET, en el conjunto de prueba entero, casi no lo notó, porque en Tatoeba apenas hay textos de dos frases. En los mensajes y en las cartas son lo habitual.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

Un error puede ser raro en el conjunto de los datos y aun así ser lo normal en un tipo de frases, y con eso basta para que el alumno lo aprenda. Cuente los errores por separado en cada tipo de frase: en los datos, antes de entrenar, y en las traducciones, después.
</div>

A partir de aquí, nuestro alumno es el de los datos revisados.

```python
BEST = "+ new, checked"
```

## 6. El resto de la lista
{: id="6-the-rest-of-the-list"}

Para lo que queda no hace falta profesor. Dos de las opciones parten de varios juegos de pesos, y es fácil confundirlas con la destilación:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/es/together-light.png" width="760" alt="Tres maneras de sacar más de varios modelos. Un ensamble ejecuta los tres y promedia sus probabilidades, y cuesta el triple. Promediar checkpoints toma varios checkpoints de un mismo entrenamiento y forma un solo modelo que cuesta como uno. La destilación usa los tres modelos solo durante el entrenamiento y deja un único alumno" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/es/together-dark.png" width="760" alt="Tres maneras de sacar más de varios modelos. Un ensamble ejecuta los tres y promedia sus probabilidades, y cuesta el triple. Promediar checkpoints toma varios checkpoints de un mismo entrenamiento y forma un solo modelo que cuesta como uno. La destilación usa los tres modelos solo durante el entrenamiento y deja un único alumno" loading="lazy">

**Un ensamble** (ensemble) son varios modelos que traducen juntos. Ya tenemos uno, los tres que enseñaron a *soft targets*.

**Promediar checkpoints** es más barato. Se toman los pesos de los últimos checkpoints de un mismo entrenamiento, se promedian número a número y queda un solo modelo, que cuesta lo que cuesta uno. En el artículo de 2017 lo hicieron con los cinco últimos checkpoints del modelo base<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Referencia 8: Vaswani, A., et al. (2017). Attention Is All You Need. NeurIPS.">8</a>]</sup>.

Martin Popel y Ondřej Bojar lo midieron, y se suelen ganar unos 0,2 puntos de BLEU con cinco minutos de trabajo<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Referencia 9: Popel, M., Bojar, O. (2018). Training Tips for the Transformer Model. Cuánto aporta promediar checkpoints.">9</a>]</sup>. Promediaremos los cuatro últimos checkpoints de *people*. Ese alumno solo siguió entrenándose con los mismos datos, y se verá cuánto aporta el promedio por sí mismo.

```python
def average(states):
    mean = {}
    for key in states[0]:
        mean[key] = sum(state[key].float() for state in states) / len(states)
    return mean


averaged = course_model(START, GPUS[0])
averaged.load_state_dict(average(checkpoints["people"]))
jobs = [translate_with(three_models(GPUS[0])), translate_with(averaged)]
for name, translations in zip(["three models together", "people, averaged"], run_all(jobs)):
    score(name, translations)
compared = ["lesson 6", "three models together", "soft targets",
            "people", "people, averaged"]
results = pd.DataFrame(scores).T.loc[compared].rename_axis("translator").reset_index()
table(results, digits=4)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">translator</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8847</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.1760</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.3722</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">three models together</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8953</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.8020</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.7123</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">soft targets</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8919</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.2219</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.2990</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8915</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.3883</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.2753</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people, averaged</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8914</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.3149</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.2172</td></tr></tbody></table></div>

Los tres modelos juntos superan al de la lección 6, que es el mejor de los tres, y consiguen el mejor BLEU de todo lo que entrenamos. También hacen el triple de trabajo en cada frase.

Su alumno, el de las etiquetas suaves, apenas lo aprovechó. Sacó 0,0004 más que el que siguió leyendo pares traducidos por personas.

Promediar no nos sirvió de nada. En nuestro entrenamiento la tasa de aprendizaje termina en cero, los cuatro últimos checkpoints son casi el mismo modelo y no hay nada que promediar.

En la tabla de abajo hay un entrenamiento en el que sí funcionó. Conservaba el calendario de la lección 6, que nunca llega a cero, y la media de sus cinco últimos checkpoints ganó 0,004.

**Entrenar más tiempo y un alumno más grande** no caben en el tiempo de este notebook. Lo hice antes, y de paso entrené desde cero algunos modelos con cada parte de los datos. Sus resultados en el mismo conjunto de prueba están en el Hub, junto a los datos:

```python
long_runs = from_hub(TEACHER_DATA, "long_runs")
table(long_runs, digits=4)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">run</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">data</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">started from</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">million weights</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">steps</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">validation loss</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scratch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.6000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,280</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9785</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.3982</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.6105</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8869</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">teacher only</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scratch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.6000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,280</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.6021</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">38.2387</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.1498</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8861</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people, 5 stops averaged</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scratch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.6000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,280</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9439</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.2807</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.2679</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8913</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people + teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people + teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scratch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.6000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,280</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9718</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.0612</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.4553</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8962</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">teacher only, with the new</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">teacher + new</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scratch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.6000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,280</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.3199</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41.0047</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.1999</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9090</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">twice the steps</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ new, checked</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.6000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9465</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.2138</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">62.7320</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9135</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">22.7M weights</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ new, checked</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scratch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22.7000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9548</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.3227</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">63.0387</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9179</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">soft targets, T = 2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.6000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.0400</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40.2044</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.3193</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8740</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">52.3M weights</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">teacher + new</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scratch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.3000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32,560</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.9365</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26.9697</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">46.2672</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8040</td></tr></tbody></table></div>

Empiece por las dos primeras filas, que responden a la pregunta de la sección 2. Un modelo aprendió de traducciones humanas y el otro, de las que hizo el profesor de las mismas frases, una por frase.

Datos más sencillos, los mismos pasos, el mismo COMET. Aquí la sencillez por sí sola no aportó nada.

El modelo de la quinta fila no ha visto jamás una traducción humana. Dos millones de traducciones del profesor le bastaron para superar a todas las filas de arriba.

Las filas sexta y séptima son lo que quedaba de la lista, y esos dos modelos aprendieron de los datos revisados. Con el doble de pasos nuestro alumno ganó otros 0,006.

El modelo de 22,7 millones de pesos empezó desde cero, dio 10 000 pasos y llegó a 0,918, lo mejor de todo lo que entrené. También conté las frases de estos dos, y las pierden tan pocas veces como las personas.

Las dos últimas filas son fracasos, y las he dejado a propósito. Una es la temperatura de la sección 4. El alumno entrenado con $$T = 2$$ acabó peor de lo que estaba antes de la lección.

La otra tiene 52 millones de pesos y una tasa de aprendizaje que en la lección 6 encontramos para un modelo cinco veces menor. La pérdida se disparó, y ahí terminó todo. Si cambia el tamaño del modelo, vuelva a ajustar la tasa de aprendizaje.

## 7. Al lado de los grandes
{: id="7-next-to-the-big-ones"}

Ahora comparemos al alumno con otros. Con el profesor, claro. Con NLLB, el traductor de Meta para doscientos idiomas, cuya versión más pequeña también es un alumno, destilado de un modelo de 54,5 mil millones de pesos<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Referencia 10: NLLB Team (2022). No Language Left Behind.">10</a>]</sup>.

Y con Qwen2.5, una familia de modelos de lenguaje generales, que no son traductores pero traducen si se les pide. Todos reciben las mismas dos mil frases inglesas:

```python
picked = random.Random(42).sample(sentences, min(2_000, len(sentences)))
part = test[test.en.isin(picked)].copy()
part_scores = []


def score_part(name, translations):
    written = list(part.en.map(translations))
    marks = comet.score(part.en, written, part.ru)
    part_scores.append({"translator": name, "COMET": sum(marks) / len(marks),
                        "BLEU": sacrebleu.corpus_bleu(written, [list(part.ru)]).score,
                        "chrF": sacrebleu.corpus_chrf(written, [list(part.ru)]).score})


@torch.no_grad()
def ask_nllb(texts, batch_size=64):
    name = "facebook/nllb-200-distilled-600M"
    words = AutoTokenizer.from_pretrained(name, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(name, dtype=torch.float16)
    model = model.to(GPUS[0]).eval()
    russian = words.convert_tokens_to_ids("rus_Cyrl")
    written = {}
    order = sorted(texts, key=len)
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        batch = words(chunk, return_tensors="pt", padding=True).to(GPUS[0])
        output = model.generate(**batch, forced_bos_token_id=russian, num_beams=4,
                                max_new_tokens=128)
        answers = words.batch_decode(output, skip_special_tokens=True)
        for text, translation in zip(chunk, answers):
            written[text] = normalize(translation)
    return written


@torch.no_grad()
def ask_qwen(texts, batch_size=32):
    name = "Qwen/Qwen2.5-1.5B-Instruct"
    words = AutoTokenizer.from_pretrained(name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16)
    model = model.to(GPUS[0]).eval()
    system = "You are a professional translator from English into Russian."
    request = "Translate this sentence into Russian. Reply with the translation only.\n\n"
    written = {}
    order = sorted(texts, key=len)
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        chats = [[{"role": "system", "content": system},
                  {"role": "user", "content": request + text}] for text in chunk]
        prompts = words.apply_chat_template(chats, tokenize=False,
                                            add_generation_prompt=True)
        batch = words(prompts, return_tensors="pt", padding=True).to(GPUS[0])
        output = model.generate(**batch, max_new_tokens=96, do_sample=False)
        answers = words.batch_decode(output[:, batch["input_ids"].shape[1]:],
                                     skip_special_tokens=True)
        for text, answer in zip(chunk, answers):
            lines = answer.strip().splitlines() or [""]
            written[text] = normalize(lines[0])
    return written
```

```python
if not SMOKE:  # several gigabytes each, so CI leaves them out
    score_part("NLLB, 600M", ask_nllb(picked))
    torch.cuda.empty_cache()
    score_part("Qwen2.5, 1.5B", ask_qwen(picked))
    torch.cuda.empty_cache()
score_part("opus-mt, the teacher", by_opus)
score_part("lesson 6's model", outputs["lesson 6"])
score_part("our student", outputs[BEST])
table(pd.DataFrame(part_scores), digits=4)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">translator</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">NLLB, 600M</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9278</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41.9791</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">62.6093</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen2.5, 1.5B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8601</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">23.8990</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">46.6605</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">opus-mt, the teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9297</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.0575</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64.2004</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6&#x27;s model</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8896</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.4609</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.8395</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">our student</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9076</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.1430</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.5794</td></tr></tbody></table></div>

El profesor sigue por delante de su alumno, NLLB queda cerca del profesor, y nuestros 9,6 millones de pesos superan a un modelo de lenguaje que tiene ciento sesenta veces más.

Alégrese, pero sin sacar grandes conclusiones. Las frases de Tatoeba son cortas y sencillas. Nuestro alumno ha leído dos millones y medio de ellas y nada más.

Con un contrato o un poema, la comparación entre nuestro alumno y Qwen saldría de otra manera. Además, el profesor tiene aquí ventaja, porque sus autores lo validaron con Tatoeba.

La calidad es la mitad del asunto. La otra mitad es la velocidad, que es para lo que se quiere un modelo pequeño:

```python
def milliseconds(translate, texts):
    start = time.perf_counter()
    for text in texts:
        translate(text)  # one at a time, as a person types them
    return round(1000 * (time.perf_counter() - start) / len(texts))


few = random.Random(SEED).sample(sentences, 3 if SMOKE else 60)
small = students[BEST].cpu()
big = AutoModelForSeq2SeqLM.from_pretrained(TEACHER).eval()


def small_greedy(text):
    return decoding.greedy(small, tokenizer, [text])


def small_beam(text):
    return decoding.beam_search(small, tokenizer, [text])


def big_greedy(text):
    return big.generate(**teacher_tokenizer([text], return_tensors="pt"), max_new_tokens=60,
                        num_beams=1)


def big_beam(text):
    return big.generate(**teacher_tokenizer([text], return_tensors="pt"), max_new_tokens=60,
                        num_beams=4)


rows = [{"decoding": "greedy", "student, ms": milliseconds(small_greedy, few),
         "teacher, ms": milliseconds(big_greedy, few)},
        {"decoding": "beam of 4", "student, ms": milliseconds(small_beam, few),
         "teacher, ms": milliseconds(big_beam, few)}]
print("milliseconds per sentence on a CPU, without a cache in the student's decoder")
display(table(pd.DataFrame(rows)))
small = small.to(GPUS[0])
```

<pre class="tfs-printed" markdown="0"><code>milliseconds per sentence on a CPU, without a cache in the student&#x27;s decoder</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">decoding</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">student, ms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">teacher, ms</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">greedy</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">77</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">208</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">beam of 4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">131</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">398</td></tr></tbody></table></div>

En un procesador corriente, el alumno va unas tres veces más rápido que su profesor, y eso que su decodificador recalcula la frase entera para cada token. Con la caché de la lección 5 la diferencia sería mayor.

La decodificación voraz (greedy) tarda poco más de la mitad de lo que tarda la búsqueda en haz, y el alumno de Kim y Rush no perdía nada con ella. ¿Y el nuestro?

```python
rows = []
for name in ["lesson 6", BEST]:
    model = contestants[name].to(GPUS[0])
    greedy = decoding.greedy(model, tokenizer, sentences)
    marks = comet.score(test.en, test.en.map(dict(zip(sentences, greedy))), test.ru)
    rows.append({"model": name, "COMET, greedy": sum(marks) / len(marks),
                 "COMET, beam of 4": scores[name]["COMET"]})
table(pd.DataFrame(rows), digits=4)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET, greedy</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET, beam of 4</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8721</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8847</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ new, checked</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9027</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9078</td></tr></tbody></table></div>

Algo pierde, pero menos de la mitad de lo que perdía el modelo de la lección 6. Ha aprendido una sola traducción para la mayoría de las frases y está más seguro de la palabra siguiente, y por eso la búsqueda en haz le ayuda menos.

## 8. Qué más aprendió el alumno
{: id="8-what-else-the-student-learned"}

En la media no se ve de dónde viene la mejora. Por eso, primero, los resultados según la longitud de la frase:

```python
words = test.en.str.split().str.len()
labels = ["1–4", "5–7", "8–10", "11–15", "over 15"]
bins = pd.cut(words, [0, 4, 7, 10, 15, 100], labels=labels)
by_length = test.groupby(bins, observed=True).agg(
    pairs=("en", "size"),
    before=("COMET lesson 6", "mean"),
    after=(f"COMET {BEST}", "mean"),
)
by_length["gain"] = by_length.after - by_length.before
table(by_length.rename_axis("words").reset_index(), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">words</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">pairs</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">before</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">after</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">gain</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1–4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7,332</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.901</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.915</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.014</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5–7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19,067</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.909</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.924</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.016</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8–10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7,155</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.874</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.903</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.029</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">11–15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.775</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.840</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.064</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">over 15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">805</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.544</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.675</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.131</td></tr></tbody></table></div>

```python
fig, ax = plt.subplots(figsize=(8, 3))
x = np.arange(len(by_length))
ax.bar(x - 0.2, by_length.before, 0.38, color=COLORS["muted"], label="before")
ax.bar(x + 0.2, by_length.after, 0.38, color=COLORS["dec"], label="after")
ax.set_xticks(x, by_length.index)
ax.set_ylim(0.4, 1)
ax.set_xlabel("words in the English sentence")
ax.set_ylabel("COMET")
ax.set_title("The longer the sentence, the more the new data help")
ax.legend()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/10/es/output-02.png" alt="COMET según la longitud de la frase, antes y después. Hasta siete palabras las dos barras son casi iguales; con más de quince, el alumno va muy por delante" loading="lazy">

Las frases cortas ganaron poco, porque había poco que mejorar. Las largas las traducía mal el modelo de la lección 6, y con ellas ganó más el alumno. No es de extrañar, si se mira qué hay en cada parte de los datos:

```python
rows = []
for name, pile in [("people", people), ("new sentences", new)]:
    long_pairs = pile.en.str.split().str.len() > 15
    rows.append({"pile": name, "pairs over 15 words": long_pairs.sum(),
                 "share": long_pairs.mean()})
table(pd.DataFrame(rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">pile</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">pairs over 15 words</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">share</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,538</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.009</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">new sentences</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64,128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.039</td></tr></tbody></table></div>

Quienes traducen en Tatoeba prefieren las frases cortas, y a ver quién se lo reprocha. El profesor tradujo todo lo que le dieron y nos dejó catorce veces más ejemplos largos. Estas son las tres frases largas del conjunto de prueba que más ganaron:

```python
test["gain"] = test[f"COMET {BEST}"] - test["COMET lesson 6"]
better = test.sort_values("gain", ascending=False).drop_duplicates("en")
long_ones = better[better.en.str.split().str.len() > 12].head(3)
rows = []
for en in long_ones.en:
    rows.append({"English": en, "before": outputs["lesson 6"][en],
                 "after": outputs[BEST][en]})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">before</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">after</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The notion of algorithm forms the core of all of the computation theory.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследование экспортированных бланк.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Определение алгоритма формирует центр всей теории вычисления.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Although Tom pretends not to be interested in Maria, he is actually strongly attached to her.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хотя Том притворяется, что Мария, он, вообще-то, сильна к ней.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хотя Том притворяется, что его не интересует Мария, он на самом деле сильно привязан к ней.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom was holding a bloody knife in his hand when the police entered the room.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том держал в руке крови в своей руке до крови.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том держал в руке кровавый нож, когда полиция вошла в комнату.</td></tr></tbody></table></div>

Si no lee ruso, en la columna del medio no se pierde nada. En la primera fila, el modelo de la lección 6 escribe algo así como *estudio de los formulario exportados*, sin concordancia y sin rastro del algoritmo.

En la tercera, Tom sostiene *en la mano de sangre en su mano hasta la sangre*. La columna de la derecha dice las tres veces lo mismo que el inglés.

Volvamos a Tom, que no se encuentra bien, y a la reina. Las traducciones de abajo son las de mi ejecución. En otra GPU los errores pueden ser otros.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/es/mistake-light.png" width="760" alt="Cómo llega al alumno el error del profesor. En los pares traducidos por personas hay 12 frases con «under the weather», y ninguna de las 12 traducciones es literal. El profesor tradujo 33 frases así, y 22 de ellas literalmente. El modelo de la lección 6, que aprendió de personas, escribe que Tom está un poco indispuesto. El alumno, que aprendió de ambos, escribe que Tom está un poco debajo del clima" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/es/mistake-dark.png" width="760" alt="Cómo llega al alumno el error del profesor. En los pares traducidos por personas hay 12 frases con «under the weather», y ninguna de las 12 traducciones es literal. El profesor tradujo 33 frases así, y 22 de ellas literalmente. El modelo de la lección 6, que aprendió de personas, escribe que Tom está un poco indispuesto. El alumno, que aprendió de ambos, escribe que Tom está un poco debajo del clima" loading="lazy">

```python
TOM = ["Tom is a bit under the weather.", "I'm not going to beat around the bush.",
       "Queen Elizabeth I passed away in 1603.", "Carrots are good for the eyesight."]
before = decoding.beam_search(contestants["lesson 6"], tokenizer, TOM)
after = decoding.beam_search(students[BEST], tokenizer, TOM)
table(pd.DataFrame({"English": TOM, "before": before, "after": after}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">before</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">after</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom is a bit under the weather.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Тому немного нездоровится.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том немного под погодой.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I&#x27;m not going to beat around the bush.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я не собираюсь ходить вокруг да около.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я не собираюсь бить по кустам.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Queen Elizabeth I passed away in 1603.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Королева Елизавета I умерла в 1603 году.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Королева Елизавета, которая я умерла в 1603 году.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Carrots are good for the eyesight.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Морковь полезна для землетрясения.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мореоты хороши для здравоохранения.</td></tr></tbody></table></div>

El modelo de la lección 6 conocía el modismo. Había aprendido de personas, y para ellas Tom está indispuesto. Nuestro alumno ha leído más pares del profesor que de personas, y ahora Tom está debajo del clima.

*Beat around the bush* es andarse por las ramas, y el alumno ahora les da golpes a los arbustos. El modelo de la lección 6 le dejó a la reina su número. El alumno lo ha convertido en pronombre, igual que el profesor, y la frase ya no hay quien la entienda: *la reina Isabel, la que yo morí en 1603*.

¿Y las zanahorias? Ya no son buenas para el terremoto. Ahora son buenas para el sistema de salud, y han dejado de ser zanahorias, porque la palabra «мореоты» no existe.

El modelo de 22,7 millones de pesos sí acertó: «Морковь хороша для зрения», la zanahoria es buena para la vista.

Queda una costumbre más, y esta se puede contar. En la sección 2 el profesor tuteaba a casi todo el mundo. ¿Con qué frecuencia lo hace cada uno?

```python
both = pd.concat([same.ru, new.ru])
rows = [{"who": "people, test set", "«ты»": friendly(test.ru)},
        {"who": "the teacher", "«ты»": friendly(both)},
        {"who": "lesson 6's model", "«ты»": friendly(outputs["lesson 6"].values())},
        {"who": "our student", "«ты»": friendly(outputs[BEST].values())}]
table(pd.DataFrame(rows), digits=2)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">who</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">«ты»</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people, test set</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.81</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6&#x27;s model</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.80</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">our student</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.92</td></tr></tbody></table></div>

El profesor no tiene toda la culpa. Nuestro modelo ya decía «ты» cuatro de cada cinco veces antes de conocerlo.

Quien siempre escribe la traducción más probable escribe también el pronombre más probable. Con el profesor la cosa empeoró, y si sus traducciones las van a leer clientes, ellos lo notarán antes que COMET.

## 9. Por dónde empezar con su propio modelo
{: id="9-what-to-try-first-on-your-own-model"}

Todo lo que probamos, en un gráfico:

```python
bars = {name: scores[name]["COMET"] for name in scores}
if not SMOKE:
    longer = long_runs.set_index("run").COMET
    for name in ["twice the steps", "22.7M weights", "soft targets, T = 2"]:
        bars[name] = longer[name]
bars = pd.Series(bars).sort_values()
start_score = scores["lesson 6"]["COMET"]
fig, ax = plt.subplots(figsize=(8, 0.42 * len(bars) + 1))
colors = [COLORS["dec"] if value > start_score else COLORS["muted"] for value in bars]
drawn = ax.barh(bars.index, bars - start_score, color=colors)
ax.bar_label(drawn, fmt="%+.3f", padding=4)
ax.margins(x=0.12)
ax.axvline(0, color=COLORS["ink"], lw=1)
ax.set_xlabel("COMET compared with lesson 6's model")
ax.set_title("What each item on the list was worth")
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/10/es/output-03.png" alt="Cuánto COMET añadió al modelo de la lección 6 cada cosa de la lista. Arriba están el modelo más grande, el doble de pasos y las frases nuevas; promediar los checkpoints no añade nada al simple entrenamiento adicional, y la temperatura 2 queda por debajo de cero" loading="lazy">

Si tiene un modelo pequeño propio, yo lo haría en este orden.

1. **Lea lo que escribe el profesor antes de entrenar con ello.** Unos pares al azar y una cuenta sencilla llevaron unos minutos. Sin eso tendríamos un alumno que, si le dan dos frases, puede traducir solo la primera.
2. **Dele frases nuevas.** Al modelo pequeño lo ayudaron más que cualquier otra cosa de la lista. Tómelas del mismo tipo de textos que el modelo va a traducir. Si son cartas a un servicio de atención al cliente, que el profesor traduzca cartas de esas.
3. **Hágalo más grande, si sus usuarios pueden esperar.** El mejor resultado es el de los 22,7 millones de pesos, y cada frase cuesta más del doble de trabajo. Vuelva a ajustar la tasa de aprendizaje.
4. **Entrene más tiempo.** Es aburrido y funciona, mientras haya datos suficientes.
5. **Promedie los checkpoints** si su tasa de aprendizaje no termina en cero. Es gratis.
6. **Deje para el final las etiquetas suaves y los ensambles.** Un ensamble se paga en cada frase que traduce. Las etiquetas suaves alargaron el entrenamiento a más del doble y aquí no aportaron nada, aunque nuestros tres profesores tampoco eran mucho mejores que su alumno. Con un profesor fuerte que comparta el vocabulario del alumno puede ser distinto. El NLLB con el que nos comparamos se destiló justo así.

Hay un truco más, y sirve contra lo que vimos en la sección anterior. Se hace todo al revés. Se toma un texto que escribieron personas *en ruso*, un modelo lo traduce al inglés y se entrena con esos pares.

Es la **retrotraducción** (back-translation)<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Referencia 11: Sennrich, R., Haddow, B., Birch, A. (2016). Improving Neural Machine Translation Models with Monolingual Data. ACL. La retrotraducción.">11</a>]</sup>. Ahora los errores de la máquina están en el inglés, que nuestro alumno solo lee, y a escribir en ruso aprende de las personas, con sus modismos y con su «вы».

Mozilla hace las dos cosas. Nosotros hicimos solo la mitad para la que ya había datos, millones de frases en inglés. Si tiene mucho texto en el idioma *al que* traduce, empiece por la otra mitad.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/es/back-light.png" width="760" alt="Dos maneras de hacer pares de entrenamiento con un modelo. La destilación parte de inglés escrito por personas y un modelo escribe el ruso, así que el alumno aprende a escribir el ruso del modelo. La retrotraducción parte de ruso escrito por personas y un modelo escribe el inglés, así que el alumno lee el inglés del modelo y aprende a escribir el ruso de las personas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/es/back-dark.png" width="760" alt="Dos maneras de hacer pares de entrenamiento con un modelo. La destilación parte de inglés escrito por personas y un modelo escribe el ruso, así que el alumno aprende a escribir el ruso del modelo. La retrotraducción parte de ruso escrito por personas y un modelo escribe el inglés, así que el alumno lee el inglés del modelo y aprende a escribir el ruso de las personas" loading="lazy">

## 10. Guardar y publicar
{: id="10-save-and-publish"}

```python
MODEL_DIR = WORK_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)
save_file(students[BEST].state_dict(), MODEL_DIR / "model.safetensors")
with open(hf_hub_download(f"xmarva/{START}", "config.json")) as f:
    (MODEL_DIR / "config.json").write_text(f.read())  # the same design as lesson 6's
print("saved:", sorted(path.name for path in MODEL_DIR.iterdir()))

MODEL_CARD = f"""---
license: cc-by-2.0
language: [en, ru]
tags: [translation, transformer, knowledge-distillation]
datasets: [xmarva/tfs-tatoeba-en-ru, xmarva/tfs-distillation-en-ru]
---
# A small English→Russian Transformer, distilled

Built in lesson 10 of the course "Transformers: from scratch to production":
https://github.com/mlsamurai/transformers-from-scratch

- lesson 6's model, trained further on people's translations and on those of opus-mt-en-ru
- COMET on the course's test set: {scores[BEST]["COMET"]:.4f}
- known habits: literal idioms, learned from its teacher, and «ты» to nearly everybody,
  which the teacher made worse
"""

HUB_USER = os.environ.get("TFS_HUB_USER")
hf_token = env.secret("HF_TOKEN")
if HUB_USER and hf_token and not SMOKE:
    api = HfApi(token=hf_token)
    model_repo = f"{HUB_USER}/tfs-transformer-en-ru-distilled"
    api.create_repo(model_repo, exist_ok=True)
    api.upload_folder(folder_path=str(MODEL_DIR), repo_id=model_repo)
    api.upload_file(path_or_fileobj=MODEL_CARD.encode(), path_in_repo="README.md",
                    repo_id=model_repo)
    print("published", model_repo)
else:
    print("not publishing; the course's copy is xmarva/tfs-transformer-en-ru-distilled")
```

<pre class="tfs-printed" markdown="0"><code>saved: [&#x27;config.json&#x27;, &#x27;model.safetensors&#x27;]
not publishing; the course&#x27;s copy is xmarva/tfs-transformer-en-ru-distilled</code></pre>

## Fuentes
{: id="references"}

1. {:#ref-1} Pavlov, E. (2022). [Training efficient neural network models for Firefox Translations](https://hacks.mozilla.org/2022/06/training-efficient-neural-network-models-for-firefox-translations/). Mozilla Hacks. El proceso actual: [mozilla/translations](https://github.com/mozilla/translations). <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Kim, Y., Rush, A. M. (2016). [Sequence-Level Knowledge Distillation](https://aclanthology.org/D16-1139/). EMNLP. *Entrenar un traductor con lo que escribe otro mayor.* <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} Gordon, M. A., Duh, K. (2019). [Explaining Sequence-Level Knowledge Distillation as Data-Augmentation for Neural Machine Translation](https://arxiv.org/abs/1912.03334). <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} Hinton, G., Vinyals, O., Dean, J. (2015). [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531). *Las etiquetas suaves y la temperatura.* <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Müller, R., Kornblith, S., Hinton, G. (2019). [When Does Label Smoothing Help?](https://arxiv.org/abs/1906.02629) NeurIPS. *Y cuándo el suavizado de etiquetas estorba a la destilación.* <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Shen, Z., Liu, Z., Xu, D., Chen, Z., Cheng, K.-T., Savvides, M. (2021). [Is Label Smoothing Truly Incompatible with Knowledge Distillation: An Empirical Study](https://arxiv.org/abs/2104.00676). ICLR. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Kocmi, T., Zouhar, V., Federmann, C., Post, M. (2024). [Navigating the Metrics Maze: Reconciling Score Magnitudes and Accuracies](https://aclanthology.org/2024.acl-long.110/). ACL. <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Vaswani, A., et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS. <a class="ref-back" href="#cite-8" aria-label="Volver al texto">&#8617;</a>
9. {:#ref-9} Popel, M., Bojar, O. (2018). [Training Tips for the Transformer Model](https://arxiv.org/abs/1804.00247). *Cuánto aporta promediar checkpoints.* <a class="ref-back" href="#cite-9" aria-label="Volver al texto">&#8617;</a>
10. {:#ref-10} NLLB Team (2022). [No Language Left Behind](https://arxiv.org/abs/2207.04672). <a class="ref-back" href="#cite-10" aria-label="Volver al texto">&#8617;</a>
11. {:#ref-11} Sennrich, R., Haddow, B., Birch, A. (2016). [Improving Neural Machine Translation Models with Monolingual Data](https://aclanthology.org/P16-1009/). ACL. *La retrotraducción.* <a class="ref-back" href="#cite-11" aria-label="Volver al texto">&#8617;</a>
12. {:#ref-12} Tiedemann, J., Thottingal, S. (2020). [OPUS-MT: Building open translation services for the World](https://aclanthology.org/2020.eamt-1.61/). EAMT. *Nuestro profesor.*
13. {:#ref-13} Qwen Team (2024). [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), ficha del modelo.
14. {:#ref-14} [Tatoeba](https://tatoeba.org), cuyas frases se publican con la licencia CC BY 2.0 FR.
{: .tfs-refs}

{% endraw %}
