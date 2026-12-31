---
layout: post
lang: es
permalink: /es/blog/2026/transformer-architectures-02-modernbert/
title: "Cómo maduró BERT, de RoBERTa a ModernBERT"
date: 2026-03-20 11:00:00
last_updated: 2026-11-02
description: "RoBERTa cambió el entrenamiento; ELECTRA, la tarea; DeBERTa, la atención; ModernBERT, el bloque. Los escribimos en PyTorch y los ponemos a prueba."
tags: [transformer-architectures, roberta, electra, deberta, modernbert, nlp]
categories: machine-learning
thumbnail: /assets/posts/arch/02/es/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/02/es/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Arquitecturas Transformer, de BERT a la difusión</strong> · lección 2 de 15 · <a href="/teaching/">todas las lecciones</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-02-roberta-modernbert">ejecutar en Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a02_modernbert.ipynb">abrir en Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">código en GitHub</a></p>

Nueve meses después de que saliera BERT, un equipo de Facebook AI y de la Universidad de Washington lo entrenó otra vez. No tocó la arquitectura, ni una capa ni una cabeza. Solo cambió el entrenamiento, que fue más largo, con más datos, con lotes más grandes y sin una de las dos tareas que vimos en la lección 1.

El resumen de su artículo cuenta el resultado: BERT «estaba muy poco entrenado, y puede igualar o superar el rendimiento de todos los modelos publicados después»<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Referencia 1: Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., &amp; Stoyanov, V. (2019). RoBERTa: a robustly optimized BERT pretraining approach. arXiv:1907.11692.">1</a>]</sup>.

Esa frase marca el tono de los cinco años siguientes. ELECTRA cambió la tarea de entrenamiento y DeBERTa, la manera en que la atención ve las posiciones. El bloque en sí no se rehízo hasta diciembre de 2024, cuando ModernBERT lo construyó con las piezas que los grandes modelos de lenguaje habían convertido entretanto en estándar.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/02/es/hero-light.png" width="760" alt="Cuatro codificadores posteriores a BERT y lo que cambió cada uno. RoBERTa, en 2019, la receta de entrenamiento; ELECTRA, en 2020, la tarea; DeBERTa, también en 2020, la atención; ModernBERT, en 2024, el bloque entero" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/02/es/hero-dark.png" width="760" alt="Cuatro codificadores posteriores a BERT y lo que cambió cada uno. RoBERTa, en 2019, la receta de entrenamiento; ELECTRA, en 2020, la tarea; DeBERTa, también en 2020, la atención; ModernBERT, en 2024, el bloque entero" loading="lazy">

En esta lección escribiremos cada uno de esos cambios y comprobaremos RoBERTa, DeBERTa y ModernBERT con los pesos reales. Después pondremos a cuatro generaciones de codificadores a hacer un trabajo que todo ingeniero conoce: clasificar las incidencias (issues) de GitHub en errores, peticiones de nuevas funciones, preguntas y documentación. Y serán incidencias de proyectos que no han visto nunca.

**Qué vamos a hacer**

1. Cargar RoBERTa en el BERT de la lección 1 con dos cambios pequeños y ver cómo trata el código el BPE por bytes.
2. Escribir la detección de tokens reemplazados de ELECTRA y hacerla competir en una T4 con el modelo de lenguaje enmascarado.
3. Escribir la atención desenredada de DeBERTa y averiguar por qué hace falta float64 para comprobarla.
4. Escribir ModernBERT, que lleva posiciones rotatorias y GeGLU, prescinde de los términos de sesgo y alterna capas de atención local y global.
5. Ajustar BERT, RoBERTa, DeBERTa-v3 y ModernBERT para que clasifiquen incidencias de repositorios desconocidos, y medir qué aporta
   leer la incidencia entera.

**Qué hace falta**: una GPU. En Kaggle, *Settings → Accelerator → GPU*; en Colab, *Runtime → Change runtime type →
T4 GPU*. El notebook descarga cuatro codificadores preentrenados y las incidencias de trece proyectos de código abierto; en una T4 tarda alrededor de una hora.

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
import json
import math
import re
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from IPython.display import display
from safetensors.torch import load_file
from tfs.viz import heatmap
from transformers import AutoModelForSequenceClassification, AutoTokenizer
# the reference implementations, for the checks
from transformers import DebertaV2Model, ModernBertModel, RobertaModel

# mixed precision skips a step when a gradient overflows; PyTorch reports it as a warning
warnings.filterwarnings("ignore", message="Detected call of `lr_scheduler.step")
SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda" or SMOKE, "This lesson fine-tunes several encoders: use a GPU."
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. RoBERTa, el mismo BERT bien entrenado
{: id="1-roberta-the-same-bert-trained-properly"}

Los autores de RoBERTa revisaron una por una las decisiones con las que se había entrenado BERT, y la mayor parte de la mejora vino de las más sencillas. BERT se entrenó con lotes de 256 secuencias; RoBERTa, con lotes de 8000. BERT leyó 16 GB de texto; RoBERTa, «más de 160 GB», y durante más tiempo.

Los cambios que suenan más ingeniosos importaron menos. En BERT las palabras ocultas de cada frase se elegían una sola vez, al preparar los datos. RoBERTa sortea máscaras nuevas cada vez que usa una secuencia, como hace `mask_tokens` en la lección 1, y el resultado fue «comparable o ligeramente mejor».

También sobraba la segunda tarea de BERT, la de distinguir la continuación verdadera de una frase elegida al azar. Suprimirla, dice el artículo, «iguala o mejora ligeramente» los resultados, así que las entradas dejaron de ser pares de frases y pasaron a ser tramos continuos de texto.

La arquitectura es la de BERT. Por tanto, nuestro BERT de la lección 1 debería admitir los pesos de RoBERTa, y los admite, con dos cambios que son herencia del programa con el que se entrenó. El primero está en las posiciones, que RoBERTa cuenta desde 2, porque el 0 y el 1 quedaron reservados para el relleno. Este es otra vez el modelo de la lección 1, en una sola celda:

```python
class Embeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config["hidden_size"]
        self.words = nn.Embedding(config["vocab_size"], d)
        self.positions = nn.Embedding(config["max_position_embeddings"], d)
        self.segments = nn.Embedding(config["type_vocab_size"], d)
        self.norm = nn.LayerNorm(d, eps=config["layer_norm_eps"])
        self.dropout = nn.Dropout(config["hidden_dropout_prob"])
        # RoBERTa numbers positions from pad_token_id + 1: fairseq kept 0 and 1 for padding
        self.first = config["pad_token_id"] + 1 if config["model_type"] == "roberta" else 0

    def forward(self, ids):
        positions = torch.arange(ids.shape[1], device=ids.device) + self.first
        segments = torch.zeros_like(ids)  # one sentence per input
        x = self.words(ids) + self.positions(positions) + self.segments(segments)
        return self.dropout(self.norm(x))


class Layer(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, eps = config["hidden_size"], config["layer_norm_eps"]
        self.heads = config["num_attention_heads"]
        self.q, self.k, self.v, self.out = (nn.Linear(d, d) for _ in range(4))
        self.norm1 = nn.LayerNorm(d, eps=eps)
        self.up = nn.Linear(d, config["intermediate_size"])
        self.down = nn.Linear(config["intermediate_size"], d)
        self.norm2 = nn.LayerNorm(d, eps=eps)
        self.dropout = nn.Dropout(config["hidden_dropout_prob"])

    def split(self, x):
        batch, length, d = x.shape
        return x.view(batch, length, self.heads, d // self.heads).transpose(1, 2)

    def forward(self, x, padding):
        q, k, v = self.split(self.q(x)), self.split(self.k(x)), self.split(self.v(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        lowest = torch.finfo(scores.dtype).min  # not -inf: see section 4
        scores = scores.masked_fill(padding[:, None, None, :], lowest)
        y = (self.dropout(scores.softmax(dim=-1)) @ v).transpose(1, 2).reshape(x.shape)
        x = self.norm1(x + self.dropout(self.out(y)))
        return self.norm2(x + self.dropout(self.down(F.gelu(self.up(x)))))


class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embeddings = Embeddings(config)
        n_layers = config["num_hidden_layers"]
        self.layers = nn.ModuleList(Layer(config) for _ in range(n_layers))

    def forward(self, ids, padding):
        x = self.embeddings(ids)
        for layer in self.layers:
            x = layer(x, padding)
        return x
```

El segundo cambio está en las dimensiones de las tablas de embeddings. RoBERTa tiene un segmento en lugar de dos, porque nunca junta dos frases para la tarea abandonada, y 514 posiciones, dos de las cuales no se usan jamás. Los nombres de sus tensores tampoco son los de Google. Siguen la convención de PyTorch, `weight` y `bias`, porque RoBERTa se entrenó con PyTorch.

```python
def roberta_names(config):
    names = {
        "embeddings.words.weight": "roberta.embeddings.word_embeddings.weight",
        "embeddings.positions.weight": "roberta.embeddings.position_embeddings.weight",
        "embeddings.segments.weight": "roberta.embeddings.token_type_embeddings.weight",
        "embeddings.norm.weight": "roberta.embeddings.LayerNorm.weight",
        "embeddings.norm.bias": "roberta.embeddings.LayerNorm.bias",
    }
    parts = {"q": "attention.self.query", "k": "attention.self.key",
             "v": "attention.self.value", "out": "attention.output.dense",
             "norm1": "attention.output.LayerNorm", "up": "intermediate.dense",
             "down": "output.dense", "norm2": "output.LayerNorm"}
    for i in range(config["num_hidden_layers"]):
        for ours, theirs in parts.items():
            for p in ("weight", "bias"):
                names[f"layers.{i}.{ours}.{p}"] = f"roberta.encoder.layer.{i}.{theirs}.{p}"
    return names


ROBERTA = "FacebookAI/roberta-base"
with open(hf_hub_download(ROBERTA, "config.json")) as f:
    roberta_config = json.load(f)
weights = load_file(hf_hub_download(ROBERTA, "model.safetensors"))
roberta = Encoder(roberta_config)
state = {ours: weights[theirs] for ours, theirs in roberta_names(roberta_config).items()}
roberta.load_state_dict(state, strict=True)
roberta = roberta.to(device).eval()

roberta_tokenizer = AutoTokenizer.from_pretrained(ROBERTA)
reference = RobertaModel.from_pretrained(ROBERTA, add_pooling_layer=False).to(device).eval()
texts = ["Segfault in torch.compile() with dynamic shapes 🚀", "Docs typo"]
check = roberta_tokenizer(texts, padding=True, return_tensors="pt").to(device)
padding = check["attention_mask"] == 0
with torch.no_grad():
    theirs = reference(**check).last_hidden_state
    ours = roberta(check["input_ids"], padding)
gap = (ours - theirs)[~padding].abs().max().item()
print(f"largest difference from Hugging Face's RoBERTa: {gap:.1e}")
assert gap < 1e-3
del reference
```

<pre class="tfs-printed" markdown="0"><code>largest difference from Hugging Face&#x27;s RoBERTa: 5.7e-06</code></pre>

El otro cambio visible de RoBERTa es el tokenizador. El WordPiece de BERT parte el texto en trozos que conoce. Si una palabra contiene un carácter desconocido, la convierte entera en `[UNK]`, el mismo token para un emoji que para un ideograma chino poco común.

RoBERTa tomó de GPT-2 el **BPE por bytes** (byte-level BPE). El texto se convierte primero en bytes, y con 256 tokens, uno para cada byte posible, se puede deletrear cualquier cosa, de modo que nada le resulta desconocido.

La `Ġ` que verá marca un token que empieza con un espacio, y parejas como `Ã¯` son los dos bytes de un solo carácter, la *ï*, impresos uno a uno.

```python
bert_tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")
samples = ["x = torch.compile(model)  # 🚀", "naïve café in Zürich, Ελλάδα"]
rows, labels = [], []
for text in samples:
    for name, tok in [("WordPiece", bert_tokenizer), ("byte BPE", roberta_tokenizer)]:
        rows.append(tok.tokenize(text))
        labels.append(name)
token_chips(rows, labels=labels, max_width=640,
            strong=lambda row, col, token: token == "[UNK]")
for name, tok in [("WordPiece", bert_tokenizer), ("byte BPE", roberta_tokenizer)]:
    unknown = sum(t == tok.unk_token for text in samples for t in tok.tokenize(text))
    print(f"{name}: {unknown} unknown tokens")
```

<pre class="tfs-printed" markdown="0"><code>WordPiece: 1 unknown tokens
byte BPE: 0 unknown tokens</code></pre>

<img class="tfs-output" src="/assets/posts/arch/02/es/output-01.png" alt="Ante el emoji de un cohete, WordPiece se rinde y el BPE por bytes lo deletrea. Los dos tokenizadores parten una línea de código que lleva ese emoji y una frase con acentos y una palabra griega. El único [UNK], en oscuro, es el del cohete" loading="lazy">

WordPiece, además, lo pasó todo a minúsculas y quitó los acentos. El BPE por bytes conserva el texto tal cual y parte en más trozos, y más pequeños, lo que ha visto poco, a veces hasta separar los bytes de un mismo carácter. En textos que mezclan prosa, código, trazas de error y emojis, como las incidencias de GitHub, eso se nota.

## 2. ELECTRA aprende de todos los tokens
{: id="2-electra-learning-from-every-token"}

El modelo de lenguaje enmascarado tiene un inconveniente que la lección 1 mencionó de pasada: solo aprende del 15% de los tokens, los que se le ocultan. ELECTRA, de Stanford y Google, le dio la vuelta al juego<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Referencia 2: Clark, K., Luong, M.-T., Le, Q. V., &amp; Manning, C. D. (2020). ELECTRA: pre-training text encoders as discriminators rather than generators. ICLR 2020.">2</a>]</sup>. Un modelo enmascarado pequeño, el **generador**, rellena los huecos con sus propias predicciones.

El modelo que de verdad nos interesa, el **discriminador**, lee el resultado y dice de *cada* token si es el original o un reemplazo. Esta tarea se llama **detección de tokens reemplazados** (replaced token detection), y su resultado más llamativo fue un modelo pequeño que, entrenado «en una GPU durante 4 días, supera a GPT (que necesitó 30 veces más cómputo)».

<img class="tfs-figure tfs-light" src="/assets/posts/arch/02/es/electra-light.png" width="760" alt="ELECTRA aprende a descubrir reemplazos. En una frase se enmascaran algunos tokens; un generador pequeño rellena cada hueco con una palabra verosímil, que a veces es la correcta; el discriminador lee el resultado y marca cada token como original o reemplazado, de modo que aprende de todos" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/02/es/electra-dark.png" width="760" alt="ELECTRA aprende a descubrir reemplazos. En una frase se enmascaran algunos tokens; un generador pequeño rellena cada hueco con una palabra verosímil, que a veces es la correcta; el discriminador lee el resultado y marca cada token como original o reemplazado, de modo que aprende de todos" loading="lazy">

El generador se entrena como un modelo enmascarado corriente, sin ningún premio por engañar al discriminador, y es pequeño. El artículo recomienda darle entre la cuarta parte y la mitad del tamaño del discriminador.

Las predicciones del generador son lo bastante buenas para que cueste descubrirlas. Si acierta por casualidad la palabra correcta, ese token cuenta como original. Al terminar el preentrenamiento, el generador se descarta.

Para ver qué se gana con todo esto, preentrenaremos desde cero dos codificadores pequeños, uno con cada tarea, en la misma GPU y durante los mismos minutos, y luego los compararemos en el trabajo de la sección 5.

Aprenderán de las propias incidencias de GitHub, que cargamos ahora. El conjunto de datos reúne las incidencias de diecisiete proyectos grandes, con sus etiquetas<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Referencia 3: open-index (2026). Open GitHub issues. Hugging Face dataset, ODC-By.">3</a>]</sup>. Cada proyecto etiqueta a su manera, así que reducimos todas las etiquetas a cuatro clases.

```python
ISSUES = "open-index/open-github-issues"
TRAIN_REPOS = ["python/cpython", "rust-lang/rust", "microsoft/TypeScript",
               "kubernetes/kubernetes", "pingcap/tidb", "swiftlang/swift",
               "ClickHouse/ClickHouse", "golang/go"]
TEST_REPOS = ["moby/moby", "etcd-io/etcd", "facebook/react", "redis/redis", "vuejs/core"]
KINDS = ["bug", "feature", "question", "docs"]
RULES = [("docs", r"\bdoc(s|umentation)?\b"), ("question", r"\bquestion\b|\bsupport\b"),
         ("feature", r"feature|enhancement|suggestion|proposal|improvement"),
         ("bug", r"\bbug\b|crash|unexpected behaviour")]
SKIP = r"not a bug|working as intended|duplicate|spam|question-answered"


def kind_of(labels):
    found = set()
    for label in labels:
        low = label.lower()
        if re.search(SKIP, low):
            return None
        for name, pattern in RULES:
            if re.search(pattern, low):
                found.add(name)
    return found.pop() if len(found) == 1 else None  # one kind, or the issue is left out


def load_issues(repo):
    path = hf_hub_download(ISSUES, f"data/issues/{repo}/0.parquet", repo_type="dataset")
    frame = pd.read_parquet(path, columns=["is_pull_request", "title", "body", "labels"])
    frame = frame[frame["is_pull_request"].astype(str) == "False"]
    if SMOKE:
        frame = frame.head(3000)
    labels = []
    for x in frame["labels"]:  # a list, the string of a list, or "null" for no labels
        if isinstance(x, str):
            labels.append(ast.literal_eval(x) if x.startswith("[") else [])
        else:
            labels.append(list(x) if x is not None else [])
    frame = frame.assign(kind=[kind_of(ls) for ls in labels], repo=repo)
    frame = frame[frame["kind"].notna()]
    text = frame["title"].fillna("") + "\n\n" + frame["body"].fillna("")
    return frame.assign(text=text)[["repo", "kind", "text"]]


issues = pd.concat([load_issues(r) for r in TRAIN_REPOS + TEST_REPOS], ignore_index=True)
table(pd.crosstab(issues["repo"], issues["kind"], margins=True).reset_index())
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">repo</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">bug</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">docs</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">feature</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">All</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ClickHouse/ClickHouse</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8,429</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">456</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,570</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3,362</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,817</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">etcd-io/etcd</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">850</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">183</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">690</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">449</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,172</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">facebook/react</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,417</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">579</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">501</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,497</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">golang/go</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3,137</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7,899</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">46</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11,082</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">kubernetes/kubernetes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14,636</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,034</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6,025</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,316</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24,011</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">microsoft/TypeScript</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11,119</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">316</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6,702</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3,315</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">21,452</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">moby/moby</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3,054</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">506</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,952</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,160</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7,672</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">pingcap/tidb</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11,258</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6,956</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">972</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19,197</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">python/cpython</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27,473</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6,944</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13,204</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">47,621</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">redis/redis</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">189</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">200</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">490</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">rust-lang/rust</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19,965</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">918</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6,934</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27,817</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">swiftlang/swift</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14,161</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,469</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">23</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15,683</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vuejs/core</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">957</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">411</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,377</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">All</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">113,508</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13,555</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58,591</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12,234</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">197,888</td></tr></tbody></table></div>

Los proyectos de `TEST_REPOS` se guardan para el final. Ni el preentrenamiento ni el ajuste fino verán una sola de sus incidencias. Los dos preentrenamientos leen las incidencias de los proyectos de entrenamiento, cortadas en trozos de 128 tokens.

```python
train_text = issues.loc[issues["repo"].isin(TRAIN_REPOS), "text"]
n_sample = min(len(train_text), 400 if SMOKE else 40000)
sample = train_text.sample(n=n_sample, random_state=SEED)
encoded = bert_tokenizer(list(sample), add_special_tokens=False, truncation=True,
                         max_length=2048)["input_ids"]
cls, sep = bert_tokenizer.cls_token_id, bert_tokenizer.sep_token_id
pieces = []
for ids in encoded:
    for start in range(0, max(1, len(ids) - 32), 126):
        piece = [cls] + ids[start:start + 126] + [sep]
        pieces.append(piece + [0] * (128 - len(piece)))
corpus = torch.tensor(pieces)
real_tokens = corpus.ne(0).sum().item()
print(f"{len(corpus):,} pieces of 128 tokens, {real_tokens / 1e6:.1f}M real tokens")
```

<pre class="tfs-printed" markdown="0"><code>221,157 pieces of 128 tokens, 27.0M real tokens</code></pre>

Los dos codificadores son el mismo BERT pequeño, con 4 capas de 256 de ancho, inicializado como el grande. El modelo enmascarado lleva la cabeza de la lección 1. El generador de ELECTRA es un codificador de una sola capa, la cuarta parte de las que tiene el discriminador, y comparte con él los embeddings de palabras. La cabeza del generador predice palabras, y la del discriminador, un número por token, *reemplazado o no*.

```python
TINY = dict(vocab_size=len(bert_tokenizer), hidden_size=256, num_hidden_layers=4,
            num_attention_heads=4, intermediate_size=1024, max_position_embeddings=512,
            type_vocab_size=2, layer_norm_eps=1e-12, hidden_dropout_prob=0.1,
            attention_probs_dropout_prob=0.1, model_type="bert", pad_token_id=0)


def init_like_bert(module):
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, std=0.02)
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)
    if isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


class WordHead(nn.Module):  # lesson 1's masked LM head: a score for every word
    def __init__(self, d, words):
        super().__init__()
        self.dense, self.norm, self.words = nn.Linear(d, d), nn.LayerNorm(d), words
        self.bias = nn.Parameter(torch.zeros(words.num_embeddings))

    def forward(self, h):
        return self.norm(F.gelu(self.dense(h))) @ self.words.weight.T + self.bias


class ReplacedHead(nn.Module):  # ELECTRA's discriminator: one score per token
    def __init__(self, d):
        super().__init__()
        self.dense, self.score = nn.Linear(d, d), nn.Linear(d, 1)

    def forward(self, h):
        return self.score(F.gelu(self.dense(h))).squeeze(-1)


def mask_tokens(ids, generator, rate=0.15):
    special = (ids == cls) | (ids == sep) | (ids == 0)
    chosen = (torch.rand(ids.shape, generator=generator) < rate) & ~special
    roll = torch.rand(ids.shape, generator=generator)
    masked = ids.clone()
    masked[chosen & (roll < 0.8)] = bert_tokenizer.mask_token_id
    swap = chosen & (roll >= 0.8) & (roll < 0.9)
    masked[swap] = torch.randint(len(bert_tokenizer), ids.shape, generator=generator)[swap]
    return masked, chosen
```

Escribimos un paso de entrenamiento para cada uno. El modelo enmascarado calcula la pérdida solo en las posiciones elegidas. ELECTRA pasa el texto enmascarado por el generador, sortea una palabra para cada posición elegida según las probabilidades que da el generador y le pide al discriminador que encuentre los reemplazos entre todos los tokens reales.

En el artículo la pérdida del discriminador pesa cincuenta veces más que la del generador, porque una decisión de sí o no por token da pérdidas mucho menores que elegir entre 30 000 palabras.

```python
def mlm_step(models, ids, generator):
    encoder, head = models
    masked, chosen = mask_tokens(ids, generator)
    logits = head(encoder(masked.to(device), (ids == 0).to(device)))
    return F.cross_entropy(logits[chosen.to(device)].float(), ids[chosen].to(device))


def electra_step(models, ids, generator):
    encoder, head, gen, gen_head = models
    masked, chosen = mask_tokens(ids, generator)
    padding = (ids == 0).to(device)
    ids, masked, chosen = ids.to(device), masked.to(device), chosen.to(device)
    gen_logits = gen_head(gen(masked, padding))[chosen].float()
    gen_loss = F.cross_entropy(gen_logits, ids[chosen])
    with torch.no_grad():
        guesses = torch.distributions.Categorical(logits=gen_logits).sample()
    corrupted = ids.clone()
    corrupted[chosen] = guesses
    replaced = (corrupted != ids).float()  # a lucky guess counts as original
    scores = head(encoder(corrupted, padding)).float()
    disc_loss = F.binary_cross_entropy_with_logits(scores[~padding], replaced[~padding])
    return gen_loss + 50 * disc_loss


def pretrain(task, minutes):
    torch.manual_seed(SEED)
    encoder = Encoder(TINY)
    if task == "mlm":
        models = [encoder, WordHead(256, encoder.embeddings.words)]
    else:
        generator_config = dict(TINY, num_hidden_layers=1)
        gen = Encoder(generator_config)
        gen.embeddings.words = encoder.embeddings.words  # shared word embeddings
        models = [encoder, ReplacedHead(256), gen, WordHead(256, encoder.embeddings.words)]
    for model in models:
        model.apply(init_like_bert)
    models = [m.to(device).train() for m in models]
    params = {id(p): p for m in models for p in m.parameters()}.values()
    optimizer = torch.optim.AdamW(params, lr=5e-4, weight_decay=0.01)
    step_fn = mlm_step if task == "mlm" else electra_step
    generator = torch.Generator().manual_seed(SEED)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")  # float16 gradients in range
    steps, start = 0, time.time()
    while time.time() - start < minutes * 60:
        for group in optimizer.param_groups:
            group["lr"] = 5e-4 * min(1.0, (steps + 1) / 500)  # warm-up, then constant
        batch = corpus[torch.randint(len(corpus), (128,), generator=generator)]
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            loss = step_fn(models, batch, generator)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optimizer)
        scaler.update()
        steps += 1
    return encoder.eval(), steps


MINUTES = 0.3 if SMOKE else 8
mlm_encoder, mlm_steps = pretrain("mlm", MINUTES)
electra_encoder, electra_steps = pretrain("electra", MINUTES)
print(f"{MINUTES} minutes each: masked LM made {mlm_steps:,} steps, "
      f"ELECTRA {electra_steps:,}")
```

<pre class="tfs-printed" markdown="0"><code>8 minutes each: masked LM made 2,661 steps, ELECTRA 2,143</code></pre>

En el mismo tiempo ELECTRA da menos pasos, porque cada uno usa dos codificadores y resulta más caro. Veremos de dos maneras lo que ha aprendido cada modelo.

La primera es con el codificador congelado. Tomamos el vector que da para cada incidencia y entrenamos encima un clasificador lineal, y nada más, para que separe los errores de las peticiones, las preguntas y la documentación.

La segunda es el ajuste fino, que es como se usan los codificadores en la práctica. A cada modelo le daremos solo cien incidencias etiquetadas de cada clase, porque el preentrenamiento importa más cuando las etiquetas escasean. A la comparación se suma un tercer codificador, que parte de pesos aleatorios. Todas las incidencias etiquetadas vienen de los proyectos de entrenamiento, y las de prueba, de los cinco desconocidos.

```python
def balanced(frame, per_kind, seed):
    parts = []
    for kind in KINDS:
        rows = frame[frame["kind"] == kind]
        parts.append(rows.sample(n=min(per_kind, len(rows)), random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


seen = issues[issues["repo"].isin(TRAIN_REPOS)]
unseen = issues[issues["repo"].isin(TEST_REPOS)]
probe_train = balanced(seen, 16 if SMOKE else 1000, SEED)
few_train = balanced(seen, 8 if SMOKE else 100, SEED + 2)
small_test = balanced(unseen, 8 if SMOKE else 300, SEED)
print(f"{len(probe_train)} issues for the probe, {len(few_train)} for fine-tuning, "
      f"{len(small_test)} test issues from unseen projects")


def macro_f1(truth, predicted):  # F1 of each kind, averaged: every kind counts the same
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    scores = []
    for c in range(len(KINDS)):
        hits = np.sum((predicted == c) & (truth == c))
        precision = hits / max(1, np.sum(predicted == c))
        recall = hits / max(1, np.sum(truth == c))
        scores.append(0.0 if hits == 0 else 2 * precision * recall / (precision + recall))
    return float(np.mean(scores))


def confusion(truth, predicted):  # rows: the actual kind, columns: what the model said
    counts = np.zeros((len(KINDS), len(KINDS)))
    for t, p in zip(truth, predicted, strict=True):
        counts[t, p] += 1
    return counts / np.maximum(1, counts.sum(axis=1, keepdims=True))


def batches(frame, size, shuffle):
    order = np.random.permutation(len(frame)) if shuffle else np.arange(len(frame))
    for k in range(0, len(frame), size):
        rows = frame.iloc[order[k:k + size]]
        enc = bert_tokenizer(list(rows["text"]), truncation=True, max_length=128,
                             padding=True, return_tensors="pt")
        labels = torch.tensor([KINDS.index(x) for x in rows["kind"]])
        yield enc["input_ids"].to(device), labels.to(device)


def pooled(encoder, ids):  # the mean of the last layer over real tokens
    real = (ids != 0).unsqueeze(-1).float()
    return (encoder(ids, ids == 0) * real).sum(1) / real.sum(1)


@torch.no_grad()
def frozen_features(encoder, frame):
    encoder.eval()
    xs, ys = [], []
    for ids, labels in batches(frame, 64, shuffle=False):
        xs.append(pooled(encoder, ids))
        ys.append(labels)
    return torch.cat(xs), torch.cat(ys)


def probe_f1(encoder):
    x, y = frozen_features(encoder, probe_train)
    x_test, y_test = frozen_features(encoder, small_test)
    mean, std = x.mean(0), x.std(0) + 1e-6
    torch.manual_seed(SEED)
    linear = nn.Linear(x.shape[1], len(KINDS)).to(device)
    optimizer = torch.optim.Adam(linear.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(300):  # the whole set at once: it is small
        loss = F.cross_entropy(linear((x - mean) / std), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    predicted = linear((x_test - mean) / std).argmax(-1)
    return macro_f1(y_test.tolist(), predicted.tolist())


def fine_tuned_f1(encoder, epochs=8):
    encoder = encoder.train()
    torch.manual_seed(SEED)
    head = nn.Linear(256, len(KINDS)).to(device)
    params = list(encoder.parameters()) + list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=0.01)
    for _ in range(epochs):
        for ids, labels in batches(few_train, 32, shuffle=True):
            loss = F.cross_entropy(head(pooled(encoder, ids)), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    encoder.eval()
    predicted, truth = [], []
    with torch.no_grad():
        for ids, labels in batches(small_test, 64, shuffle=False):
            predicted += head(pooled(encoder, ids)).argmax(-1).tolist()
            truth += labels.tolist()
    return macro_f1(truth, predicted)


untrained = Encoder(TINY)
untrained.apply(init_like_bert)
untrained = untrained.to(device)
race = []
for name, steps, encoder in [("none, random weights", 0, untrained),
                             ("masked LM", mlm_steps, mlm_encoder),
                             ("ELECTRA", electra_steps, electra_encoder)]:
    probe = probe_f1(encoder)  # before fine-tuning changes the weights
    fine = fine_tuned_f1(encoder)
    race.append({"pre-training": name, "steps": steps, "frozen + linear probe": probe,
                 "fine-tuned on 400 issues": fine})
table(pd.DataFrame(race))
```

<pre class="tfs-printed" markdown="0"><code>4000 issues for the probe, 400 for fine-tuning, 1200 test issues from unseen projects</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">pre-training</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">steps</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">frozen + linear probe</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">fine-tuned on 400 issues</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">none, random weights</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.47</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.30</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">masked LM</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,661</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.45</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.49</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ELECTRA</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,143</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.47</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.32</td></tr></tbody></table></div>

Empecemos por la columna de los vectores congelados (`frozen + linear probe`). En un codificador sin entrenar, el vector promedio de una incidencia es un saco de palabras representadas por vectores aleatorios. Aun así, un clasificador lineal acierta con él mucho más que si contestara al azar, porque las palabras de una incidencia dicen mucho de su clase. Ocho minutos de preentrenamiento no mejoraron esos vectores en ninguno de los dos modelos.

El preentrenamiento se nota en el ajuste fino con pocas etiquetas. El modelo enmascarado queda muy por delante del que parte de pesos aleatorios, y ese es, en miniatura, el efecto de la lección 1. Con ELECTRA, en nuestra carrera, ese efecto no apareció. Su discriminador, después del ajuste, queda a la altura del codificador que empezó de cero.

La ELECTRA más pequeña del artículo se entrenó cuatro días en una GPU, unas setecientas veces nuestro presupuesto, y su generador era más estrecho que el discriminador, mientras que el nuestro tiene la misma anchura y una sola capa. La ventaja de la que habla el artículo se midió en esas condiciones.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

Una carrera tan corta solo muestra lo que pasa en los primeros ocho minutos, y en ellos ganó la tarea más sencilla. Es otra vez la lección de RoBERTa. Una idea vale lo que vale la receta con la que se entrena, y la nuestra es un boceto.
</div>

## 3. DeBERTa separa la palabra de su posición
{: id="3-deberta-positions-as-vectors-of-their-own"}

BERT suma a la entrada el vector de la palabra y el de la posición, y desde ese momento cada token es un solo vector en el que se mezclan qué palabra es y dónde está.

DeBERTa, de Microsoft, mantiene los dos separados, y a eso lo llama atención desenredada (disentangled attention)<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Referencia 4: He, P., Liu, X., Gao, J., &amp; Chen, W. (2020). DeBERTa: decoding-enhanced BERT with disentangled attention. ICLR 2021.">4</a>]</sup>. Las posiciones son relativas, es decir, distancias de un token a otro, y en cada capa la puntuación de atención entre los tokens $$i$$ y $$j$$ es la suma de tres términos:

$$
A_{ij} = \underbrace{q_i^{c} \cdot k_j^{c}}_{\text{contenido a contenido}}
       + \underbrace{q_i^{c} \cdot k_{\delta(i,j)}^{r}}_{\text{contenido a posición}}
       + \underbrace{k_j^{c} \cdot q_{\delta(j,i)}^{r}}_{\text{posición a contenido}},
\qquad \text{todo ello multiplicado por } \frac{1}{\sqrt{3d}} .
$$

Aquí $$q^c, k^c$$ son las consultas y las claves de siempre, las de los tokens. Las otras, $$q^r, k^r$$, se calculan con las mismas matrices de proyección a partir de una tabla de embeddings de posiciones relativas, y $$\delta(i, j)$$ es la distancia de $$i$$ a $$j$$, asignada a una cubeta (bucket). El segundo término pregunta qué busca la primera palabra a esa distancia, y el tercero, qué ofrece la segunda a una palabra situada a esa distancia. En el factor de escala hay un 3 en lugar de un 1, porque se suman tres términos.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/02/es/deberta-light.png" width="760" alt="La puntuación de atención de DeBERTa es una suma de tres términos. De contenido a contenido, como en BERT; de contenido a posición, la consulta del primer token con el embedding de la distancia entre los dos; de posición a contenido, la clave del segundo token con la distancia vista desde el otro lado" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/02/es/deberta-dark.png" width="760" alt="La puntuación de atención de DeBERTa es una suma de tres términos. De contenido a contenido, como en BERT; de contenido a posición, la consulta del primer token con el embedding de la distancia entre los dos; de posición a contenido, la clave del segundo token con la distancia vista desde el otro lado" loading="lazy">

Funcionó. A finales de 2020 una DeBERTa de 1500 millones de parámetros fue el primer modelo que superó la puntuación humana en SuperGLUE, un benchmark diseñado para que a los modelos les resultara difícil. Obtuvo 89,9 puntos, y las personas, 89,8. El propio anuncio de Microsoft añadía que el modelo «no alcanza en modo alguno la inteligencia humana en la comprensión del lenguaje natural»<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Referencia 5: Microsoft Research, 2021. microsoft.com.">5</a>]</sup>.

DeBERTa-v3 reparte las distancias en cubetas, 256 hacia cada lado. Hasta los 128 tokens cada distancia tiene su propia cubeta, y a partir de ahí las cubetas se van ensanchando de forma logarítmica. Gracias a eso, un modelo entrenado con entradas de 512 tokens todavía distingue lo cercano de lo lejano en entradas más largas:

```python
def log_buckets(relative, buckets=256, max_position=512):
    mid = buckets // 2
    sign = torch.sign(relative)
    near = (relative < mid) & (relative > -mid)
    size = torch.where(near, torch.tensor(mid - 1), relative.abs())
    scale = math.log((max_position - 1) / mid)
    far = torch.ceil(torch.log(size / mid) / scale * (mid - 1)) + mid
    return torch.where(size <= mid, relative, (far * sign).long())


distance = torch.arange(-700, 701)
fig, ax = plt.subplots(figsize=(6.4, 3.4))
ax.plot(distance, log_buckets(distance), color=COLORS["att"])
ax.set_title("DeBERTa-v3's bucket for each relative distance")
ax.set_xlabel("distance from the query to the key, tokens")
ax.set_ylabel("bucket")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/02/es/output-02.png" alt="Hasta los 128 tokens cada distancia tiene su propia cubeta. En horizontal, la distancia de la consulta a la clave, en tokens; en vertical, el número de la cubeta. La línea es recta en el centro y se va aplanando hacia los dos extremos" loading="lazy">

Por lo demás, una capa de DeBERTa-v3 es una capa de BERT, con GELU y con la normalización después de la suma. La v3 no tiene posiciones absolutas en ninguna parte, ni siquiera a la entrada.

```python
class DebertaLayer(Layer):
    def forward(self, x, padding, rel, relative, span=256):
        q, k, v = self.split(self.q(x)), self.split(self.k(x)), self.split(self.v(x))
        pq, pk = self.split(self.q(rel)), self.split(self.k(rel))  # same projections
        n, heads = x.shape[1], self.heads
        shape = (x.shape[0], heads, n, n)
        c2p_index = (relative + span).clamp(0, 2 * span - 1).expand(shape)
        p2c_index = (-relative + span).clamp(0, 2 * span - 1).expand(shape)
        content = q @ k.transpose(-2, -1)
        c2p = torch.gather(q @ pk.transpose(-2, -1), -1, c2p_index)
        p2c = torch.gather(k @ pq.transpose(-2, -1), -1, p2c_index).transpose(-1, -2)
        scores = (content + c2p + p2c) / math.sqrt(3 * q.shape[-1])
        lowest = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(padding[:, None, None, :], lowest)
        y = (self.dropout(scores.softmax(dim=-1)) @ v).transpose(1, 2).reshape(x.shape)
        x = self.norm1(x + self.dropout(self.out(y)))
        return self.norm2(x + self.dropout(self.down(F.gelu(self.up(x)))))


class Deberta(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, eps = config["hidden_size"], config["layer_norm_eps"]
        self.span = config["position_buckets"]
        self.words = nn.Embedding(config["vocab_size"], d)
        self.norm = nn.LayerNorm(d, eps=eps)
        self.distances = nn.Embedding(2 * self.span, d)
        self.distance_norm = nn.LayerNorm(d, eps=eps)
        n_layers = config["num_hidden_layers"]
        self.layers = nn.ModuleList(DebertaLayer(config) for _ in range(n_layers))

    def forward(self, ids, padding):
        x = self.norm(self.words(ids)) * (~padding)[..., None]
        positions = torch.arange(ids.shape[1], device=ids.device)
        relative = log_buckets(positions[:, None] - positions[None, :], self.span)
        rel = self.distance_norm(self.distances.weight)[None]
        for layer in self.layers:
            x = layer(x, padding, rel, relative, self.span)
        return x
```

Microsoft publicó los pesos de DeBERTa-v3 como un pickle de PyTorch en lugar de safetensors. Con `weights_only=True` se cargan los tensores y se rechaza cualquier otra cosa que pueda venir dentro del pickle.

```python
DEBERTA = "microsoft/deberta-v3-base"
with open(hf_hub_download(DEBERTA, "config.json")) as f:
    deberta_config = json.load(f)
deberta_file = hf_hub_download(DEBERTA, "pytorch_model.bin")
deberta_weights = torch.load(deberta_file, map_location="cpu", weights_only=True)
names = {"words.weight": "deberta.embeddings.word_embeddings.weight",
         "norm.weight": "deberta.embeddings.LayerNorm.weight",
         "norm.bias": "deberta.embeddings.LayerNorm.bias",
         "distances.weight": "deberta.encoder.rel_embeddings.weight",
         "distance_norm.weight": "deberta.encoder.LayerNorm.weight",
         "distance_norm.bias": "deberta.encoder.LayerNorm.bias"}
parts = {"q": "attention.self.query_proj", "k": "attention.self.key_proj",
         "v": "attention.self.value_proj", "out": "attention.output.dense",
         "norm1": "attention.output.LayerNorm", "up": "intermediate.dense",
         "down": "output.dense", "norm2": "output.LayerNorm"}
for i in range(deberta_config["num_hidden_layers"]):
    for ours, theirs in parts.items():
        for p in ("weight", "bias"):
            names[f"layers.{i}.{ours}.{p}"] = f"deberta.encoder.layer.{i}.{theirs}.{p}"
deberta = Deberta(deberta_config)
deberta.load_state_dict({o: deberta_weights[t] for o, t in names.items()}, strict=True)
deberta.eval()

deberta_tokenizer = AutoTokenizer.from_pretrained(DEBERTA)
reference = DebertaV2Model.from_pretrained(DEBERTA).eval()
trace = "Traceback (most recent call last): File 'train.py', line 12 " * 25
check = deberta_tokenizer([trace], return_tensors="pt")
for dtype in (torch.float32, torch.float64):
    with torch.no_grad():
        theirs = reference.to(dtype)(**check).last_hidden_state
        ours = deberta.to(dtype)(check["input_ids"], check["attention_mask"] == 0)
    print(f"{str(dtype)[6:]}: largest difference {(ours - theirs).abs().max().item():.1e}, "
          f"largest activation {theirs.abs().max().item():.1f}")
del reference, deberta, deberta_weights
```

<pre class="tfs-printed" markdown="0"><code>float32: largest difference 1.7e-05, largest activation 9.5
float64: largest difference 3.1e-07, largest activation 9.5</code></pre>

En float32 las dos implementaciones coinciden hasta el cuarto o quinto decimal, y la diferencia es el redondeo de sumar los mismos números en otro orden. En float64 coinciden hasta el sexto. Nuestras cuarenta líneas son la atención de DeBERTa.

El `.to(dtype)` explícito de ese bucle está ahí por una razón que me costó descubrir mientras escribía esta lección.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Trampa</p>

Microsoft guardó los pesos de DeBERTa-v3 en float16, y las versiones recientes de `transformers` cargan cada modelo con la precisión de su checkpoint. Si se compara sin la conversión, la referencia trabaja en media precisión sin avisar, y los dos modelos difieren ya en el segundo decimal, que es justo lo que se vería con un error en la atención. La manera más rápida de distinguir un error de un redondeo es pasar los dos modelos a float64. Si era un error, sigue ahí; si era redondeo, desaparece.
</div>

## 4. ModernBERT, un codificador hecho con piezas de LLM
{: id="4-modernbert-an-encoder-rebuilt-from-llm-parts"}

Durante más de cuatro años después de DeBERTa, los modelos que solo tienen decodificador se llevaron toda la atención y casi todas las mejoras. ModernBERT, de Answer.AI y LightOn, trajo esas mejoras de vuelta a un codificador<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Referencia 6: Warner, B., Chaffin, A., Clavié, B., Weller, O., Hallström, O., Taghadouini, S., Gallagher, A., Biswas, R., Ladhak, F., Aarsen, T., Cooper, N., Adams, G., Howard, J., &amp; Poli, I. (2024). Smarter, better, faster, longer: a modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference. arXiv:2412.13663.">6</a>]</sup>.

Casi todas las piezas de su bloque ya han aparecido en nuestros cursos, la mayoría en la lección 5 del primero. Son la normalización antes de cada subcapa (pre-norm), las posiciones rotatorias (RoPE) en lugar de aprendidas, una capa feed-forward con compuerta (GeGLU, la variante con GELU de la SwiGLU de Llama) y ningún término de sesgo, salvo en la última capa, la que puntúa el vocabulario.

La pieza nueva es la ventana. En la mayoría de las capas cada token atiende solo a una ventana de 128 tokens a su alrededor, y en una de cada tres, al texto entero. El modelo se entrenó con 2 billones de tokens de texto y código, con el 30% de los tokens enmascarados en lugar del 15%, y sus autores hablan de «una gran mejora de Pareto sobre los codificadores anteriores», es decir, mejor y más rápido a la vez.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/02/es/modernbert-light.png" width="760" alt="Las 22 capas de ModernBERT-base. Una de cada tres, empezando por la primera, atiende al texto entero, con posiciones rotatorias de base 160 000; las demás, a una ventana de 128 tokens, con base 10 000. Todas normalizan antes de cada subcapa, no llevan términos de sesgo y tienen una red feed-forward GeGLU" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/02/es/modernbert-dark.png" width="760" alt="Las 22 capas de ModernBERT-base. Una de cada tres, empezando por la primera, atiende al texto entero, con posiciones rotatorias de base 160 000; las demás, a una ventana de 128 tokens, con base 10 000. Todas normalizan antes de cada subcapa, no llevan términos de sesgo y tienen una red feed-forward GeGLU" loading="lazy">

```python
MODERNBERT = "answerdotai/ModernBERT-base"
with open(hf_hub_download(MODERNBERT, "config.json")) as f:
    modern_config = json.load(f)


def rotate(x, theta):
    d = x.shape[-1]
    inv = 1.0 / theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    angles = torch.arange(x.shape[-2], device=x.device, dtype=torch.float32)[:, None] * inv
    cos, sin = torch.cat([angles.cos()] * 2, -1), torch.cat([angles.sin()] * 2, -1)
    half = d // 2
    return x * cos + torch.cat([-x[..., half:], x[..., :half]], -1) * sin


class ModernLayer(nn.Module):
    def __init__(self, config, index):
        super().__init__()
        d, eps = config["hidden_size"], config["norm_eps"]
        self.heads = config["num_attention_heads"]
        self.is_global = index % config["global_attn_every_n_layers"] == 0
        self.theta = config["global_rope_theta" if self.is_global else "local_rope_theta"]
        self.half_window = config["local_attention"] // 2
        # the first layer reads the embeddings' norm directly, so it has none of its own
        if index > 0:
            self.attn_norm = nn.LayerNorm(d, eps=eps, bias=False)
        else:
            self.attn_norm = nn.Identity()
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        self.mlp_norm = nn.LayerNorm(d, eps=eps, bias=False)
        self.up = nn.Linear(d, 2 * config["intermediate_size"], bias=False)
        self.down = nn.Linear(config["intermediate_size"], d, bias=False)

    def attention(self, x, padding):
        b, n, d = x.shape
        qkv = self.qkv(x).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = rotate(qkv[0], self.theta), rotate(qkv[1], self.theta), qkv[2]
        hidden = padding[:, None, None, :]
        if not self.is_global:
            position = torch.arange(n, device=x.device)
            distance = (position[:, None] - position[None, :]).abs()
            hidden = hidden | (distance > self.half_window)
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        weights = scores.masked_fill(hidden, torch.finfo(scores.dtype).min).softmax(-1)
        return self.out((weights @ v).transpose(1, 2).reshape(b, n, d))

    def forward(self, x, padding):
        x = x + self.attention(self.attn_norm(x), padding)
        h, gate = self.up(self.mlp_norm(x)).chunk(2, dim=-1)  # GeGLU
        return x + self.down(F.gelu(h) * gate)


class ModernBert(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, eps = config["hidden_size"], config["norm_eps"]
        self.words = nn.Embedding(config["vocab_size"], d)
        self.norm = nn.LayerNorm(d, eps=eps, bias=False)
        n_layers = config["num_hidden_layers"]
        self.layers = nn.ModuleList(ModernLayer(config, i) for i in range(n_layers))
        self.final_norm = nn.LayerNorm(d, eps=eps, bias=False)

    def forward(self, ids, padding):
        x = self.norm(self.words(ids))
        for layer in self.layers:
            x = layer(x, padding)
        return self.final_norm(x)
```

En una capa local, una posición de relleno que quede lejos de todos los tokens reales tiene ocultas todas las claves, unas por ser relleno y otras por la distancia. Un softmax en el que solo hay $$-\infty$$ da `nan`, y `nan` multiplicado por un peso de cero sigue siendo `nan`, que en la capa siguiente contaminaría los tokens reales. Por eso el código de arriba pone en las puntuaciones ocultas, en lugar de $$-\infty$$, el número finito más negativo, y así esas filas son inofensivas.

```python
weights = load_file(hf_hub_download(MODERNBERT, "model.safetensors"))
names = {"words.weight": "model.embeddings.tok_embeddings.weight",
         "norm.weight": "model.embeddings.norm.weight",
         "final_norm.weight": "model.final_norm.weight"}
for i in range(modern_config["num_hidden_layers"]):
    for ours, theirs in [("qkv", "attn.Wqkv"), ("out", "attn.Wo"), ("up", "mlp.Wi"),
                         ("down", "mlp.Wo"), ("mlp_norm", "mlp_norm")]:
        names[f"layers.{i}.{ours}.weight"] = f"model.layers.{i}.{theirs}.weight"
    if i > 0:
        names[f"layers.{i}.attn_norm.weight"] = f"model.layers.{i}.attn_norm.weight"
modern = ModernBert(modern_config)
modern.load_state_dict({o: weights[t] for o, t in names.items()}, strict=True)
modern = modern.to(device).eval()

modern_tokenizer = AutoTokenizer.from_pretrained(MODERNBERT)
reference = ModernBertModel.from_pretrained(MODERNBERT, attn_implementation="eager")
reference = reference.to(device).eval()
check = modern_tokenizer([trace, "Docs typo"], padding=True, return_tensors="pt").to(device)
padding = check["attention_mask"] == 0
with torch.no_grad():
    theirs = reference(**check).last_hidden_state
    ours = modern(check["input_ids"], padding)
gap = (ours - theirs)[~padding].abs().max().item()
length = check["input_ids"].shape[1]
print(f"{length} tokens, largest difference from Hugging Face's ModernBERT: {gap:.1e}")
assert gap < 1e-3
del reference
```

<pre class="tfs-printed" markdown="0"><code>403 tokens, largest difference from Hugging Face&#x27;s ModernBERT: 1.6e-04</code></pre>

¿Qué se ahorra con la ventana? En una capa global hay $$n$$ tokens y cada uno atiende a los $$n$$; en una local, a 129 como mucho. Contemos los pares de las 22 capas de ModernBERT-base:

```python
rows = []
for n in [512, 2048, 8192]:
    pairs = sum(n * n if layer.is_global else n * min(n, 2 * layer.half_window + 1)
                for layer in modern.layers)
    rows.append({"tokens": n, "attended pairs": f"{pairs / 1e6:,.0f}M",
                 "share of an all-global model": f"{pairs / (22 * n * n):.0%}"})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">attended pairs</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">share of an all-global model</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3M</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">52%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">37M</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">40%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8,192</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">552M</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">37%</td></tr></tbody></table></div>

<p class="takeaway" markdown="1">Cuanto más larga es la entrada, menor es la parte del costo que corresponde a las capas locales, y el total se acerca al de las ocho globales. Con 8192 tokens, la longitud para la que se entrenó ModernBERT, ese total es el 37% de lo que costaría un modelo con todas las capas globales.</p>

En las GPU con FlashAttention ese ahorro se convierte en tiempo real. Para la T4 no hay un kernel que calcule la atención por ventanas, así que aquí la máscara solo oculta puntuaciones que se calculan de todos modos.

## 5. Incidencias de proyectos desconocidos
{: id="5-triage-for-projects-the-model-has-never-seen"}

Todo proyecto grande recibe más incidencias de las que sus responsables pueden leer el día en que llegan. Lo primero que se hace con una nueva es decidir si es un error, una petición de una nueva función, una pregunta o un problema de la documentación.

Un modelo que lo haga bien ahorra mucho tiempo. La prueba honesta es darle un proyecto que no haya visto en el entrenamiento, porque ahí es donde se usaría una herramienta nueva.

Las cuatro generaciones reciben el mismo trabajo. Para entrenar hay 6000 incidencias etiquetadas de los ocho proyectos de entrenamiento, 1500 de cada clase, y para la prueba, las de los cinco proyectos desconocidos, 400 de cada clase. Cada modelo es el codificador preentrenado con una cabeza de clasificación, se ajusta durante dos épocas con la misma receta y lee los primeros 256 tokens de cada incidencia.

```python
train_set = balanced(seen, 8 if SMOKE else 1500, SEED + 1)
test_set = balanced(unseen, 4 if SMOKE else 400, SEED + 1)
TOKENS, EPOCHS = (64, 1) if SMOKE else (256, 2)  # CI checks the code on a CPU, briefly
lengths = [len(modern_tokenizer(t)["input_ids"]) for t in test_set["text"]]
print(f"test issues longer than 256 tokens: {np.mean(np.array(lengths) > 256):.0%}, "
      f"longer than 1,024: {np.mean(np.array(lengths) > 1024):.0%}")
example = test_set[test_set["kind"] == "bug"].iloc[0]
print(example["repo"], "|", example["kind"], "\n", example["text"][:700])
```

<pre class="tfs-printed" markdown="0"><code>test issues longer than 256 tokens: 56%, longer than 1,024: 21%
moby/moby | bug 
 docker push fails when DNS `AAAA` response with 0 answers beats `A` response with 1 answer

I&#x27;ve been experiencing an issue with docker push for a local, ipv4 only registry. Every once in a while, it&#x27;ll fail, with `dial tcp: lookup registry.weave.local: no such host`, only to succeed after.

I&#x27;ve run wireshark and have confirmed that Docker is issuing an `A` and `AAAA` DNS query simultaneously, and when the `AAAA` response comes back first, I get the error. Most of the time, the `A` response comes back first, and it succeeds.

Also, I&#x27;ve confirmed that AAAA is responding correctly with &quot;No answer&quot;.

![Screen shot from wireshark showing the proper AAAA response](https://files.gitter.im/docker</code></pre>

```python
ENCODERS = {"BERT": "google-bert/bert-base-uncased", "RoBERTa": ROBERTA,
            "DeBERTa-v3": DEBERTA, "ModernBERT": MODERNBERT}


def fine_tune(name, max_length, label, epochs=EPOCHS, lr=3e-5, batch_size=16):
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(ENCODERS[name])
    model = AutoModelForSequenceClassification.from_pretrained(ENCODERS[name],
                                                               num_labels=len(KINDS))
    model = model.float().to(device)  # some checkpoints are stored in float16
    steps = epochs * math.ceil(len(train_set) / batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup = max(1, steps // 10)

    def rate(step):
        return min((step + 1) / warmup, max(0.0, (steps - step) / max(1, steps - warmup)))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    def batches(frame, size, shuffle):
        order = np.random.permutation(len(frame)) if shuffle else np.arange(len(frame))
        for k in range(0, len(frame), size):
            rows = frame.iloc[order[k:k + size]]
            enc = tokenizer(list(rows["text"]), truncation=True, max_length=max_length,
                            padding=True, return_tensors="pt").to(device)
            labels = torch.tensor([KINDS.index(x) for x in rows["kind"]], device=device)
            yield enc, labels

    t0 = time.time()
    model.train()
    for _ in range(epochs):
        for enc, labels in batches(train_set, batch_size, shuffle=True):
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                loss = F.cross_entropy(model(**enc).logits.float(), labels)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
    train_minutes = (time.time() - t0) / 60
    model.eval()
    predicted, truth = [], []
    t0 = time.time()
    half = torch.autocast(device, dtype=torch.float16, enabled=device == "cuda")
    with torch.no_grad(), half:
        for enc, labels in batches(test_set, 32, shuffle=False):
            predicted += model(**enc).logits.argmax(-1).tolist()
            truth += labels.tolist()
    per_second = len(test_set) / (time.time() - t0)
    result = {"model": label, "tokens": max_length,
              "macro F1": macro_f1(truth, predicted),
              "train, min": train_minutes, "issues/s": per_second}
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return result, confusion(truth, predicted)


results, confusions = [], {}
for name in ENCODERS:
    result, confusions[name] = fine_tune(name, TOKENS, label=name)
    results.append(result)
    print(f"{name}: macro F1 {result['macro F1']:.3f}", flush=True)
table(pd.DataFrame(results))
```

<pre class="tfs-printed" markdown="0"><code>BERT: macro F1 0.703
RoBERTa: macro F1 0.717
DeBERTa-v3: macro F1 0.728
ModernBERT: macro F1 0.730</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">macro F1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">train, min</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">issues/s</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BERT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">223.35</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">RoBERTa</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.72</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.92</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">220.92</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DeBERTa-v3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.73</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">119.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ModernBERT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.73</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.93</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">113.90</td></tr></tbody></table></div>

La tabla pide una segunda mirada antes de sacar conclusiones. Cada número sale de una sola ejecución, con una sola semilla y 1600 incidencias de prueba, así que las diferencias de uno o dos puntos están dentro del ruido.

Con esa salvedad, el orden de la tabla es el cronológico. RoBERTa mejora a BERT con exactamente el mismo bloque, solo por el entrenamiento; DeBERTa-v3 y ModernBERT añaden un poco más y empatan entre sí.

En esta GPU los dos empatan también en velocidad, que es más o menos la mitad de la de BERT. La rapidez de ModernBERT viene de FlashAttention y de trabajar sin relleno (unpadding), y una T4 no puede aprovechar ninguna de las dos cosas.

Falta probar lo que solo ModernBERT sabe hacer, leer textos largos. BERT, RoBERTa y DeBERTa-v3 se entrenaron con 512 tokens como máximo; ModernBERT, con 8192. Las incidencias son largas, con registros y trazas de error, así que le dejaremos leer cuatro veces más:

```python
LONG = f"ModernBERT, {4 * TOKENS:,} tokens"
long_result, confusions[LONG] = fine_tune("ModernBERT", 4 * TOKENS, LONG, batch_size=8)
results.append(long_result)
display(table(pd.DataFrame(results)))

fig, ax = plt.subplots(figsize=(6.4, 3.8))
for row in results:
    color = COLORS["att"] if row["model"].startswith("ModernBERT") else COLORS["enc"]
    ax.scatter(row["issues/s"], row["macro F1"], s=60, color=color)
    ax.annotate(row["model"], (row["issues/s"], row["macro F1"]), xytext=(6, 4),
                textcoords="offset points", fontsize=9)
ax.set_title("Triage of unseen projects: quality against speed")
ax.set_xlabel("issues classified per second on this GPU")
ax.set_ylabel("macro F1")
plt.show()
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">macro F1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">train, min</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">issues/s</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BERT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">223.35</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">RoBERTa</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.72</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.92</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">220.92</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DeBERTa-v3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.73</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">119.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ModernBERT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.73</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.93</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">113.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ModernBERT, 1,024 tokens</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.73</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26.31</td></tr></tbody></table></div>

<img class="tfs-output" src="/assets/posts/arch/02/es/output-03.png" alt="Los modelos más nuevos aciertan algo más y van a la mitad de velocidad. En horizontal, las incidencias clasificadas por segundo; en vertical, el macro F1. ModernBERT con 1024 tokens está arriba a la izquierda, casi a la misma altura que con 256 y mucho más lento" loading="lazy">

```python
best = max(results, key=lambda row: row["macro F1"])["model"]
heatmap(confusions[best], rows=KINDS, cols=KINDS, annotate=True, fmt="{:.2f}", cell=0.6,
        title=f"{best}: what each kind of issue was taken for", xlabel="predicted",
        ylabel="actual", role="enc")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/02/es/output-04.png" alt="Casi un tercio de los informes de error se clasificó como preguntas. Cada fila es la clase real de la incidencia y cada columna, la que predijo ModernBERT con 1024 tokens. En la diagonal, los aciertos: bug 0,65, feature 0,68, question 0,79 y docs 0,79" loading="lazy">

<p class="takeaway" markdown="1">Leer cuatro veces más de cada incidencia no cambió nada. ModernBERT tardó cuatro veces más en entrenarse y clasificó cuatro veces más despacio para llegar al mismo macro F1, 0,73.</p>

La clase de una incidencia se decide en el título y el primer párrafo, y la traza de error que viene debajo no añade nada. El contexto largo compensa cuando la respuesta está repartida por todo el documento, como los datos personales en los documentos financieros de la lección 1.

Los fallos que quedan se concentran en un punto. Casi un tercio de los informes de error se clasificó como preguntas. Muchas veces lo son («¿esto es normal?»), y las etiquetas de los propios proyectos no coinciden en dónde termina un error y empieza una pregunta.

## 6. Cuál elegir hoy
{: id="6-which-one-to-use-today"}

Los codificadores no son piezas de museo. El día en que escribí esta lección, los cuatro modelos más descargados del Hub de Hugging Face eran codificadores pequeños de tipo BERT que convierten textos en vectores para la búsqueda, y el primero llevaba más de cien millones de descargas en un mes<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Referencia 7: Hugging Face, 2026. huggingface.co.">7</a>]</sup>. De ellos trata la próxima lección.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Idea clave</p>

Si un proyecto nuevo necesita un codificador, ModernBERT es una buena primera opción. Lee entradas largas, se entrenó con código además de prosa y es rápido donde hay FlashAttention.
</div>

DeBERTa-v3 sigue siendo muy buena para textos cortos en inglés cuando el último punto de exactitud importa más que la velocidad, y, tras años de competencias en Kaggle, todas las maneras de ajustarla están más que probadas.

Conviene conocer RoBERTa y BERT por sus descendientes. El Hub está lleno de modelos que salieron de ellos, ajustados para una tarea u otra, y un modelo ya ajustado supera muchas veces a un modelo base mejor que haya que ajustar con menos datos.

El otro resultado de la lección es de método. RoBERTa ganó sin tocar la arquitectura, ELECTRA tampoco la tocó, y en nuestra pequeña carrera bastó con cambiar la tarea de entrenamiento para que cambiara el resultado. Cuando un artículo cuente que una arquitectura nueva le gana a una vieja, pregunte primero si la vieja se entrenó igual de bien.

Y este es el pasaporte de ModernBERT:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/02/es/passport-light.png" width="760" alt="El pasaporte de ModernBERT. Publicado en diciembre de 2024 por Answer.AI y LightOn. Tipo: codificador. Preentrenamiento: modelo de lenguaje enmascarado, con el 30% de los tokens enmascarados, en 2 billones de tokens de texto y código. La atención alterna capas globales y ventanas de 128 tokens. Posiciones rotatorias, 8192 tokens. LayerNorm antes de cada subcapa, sin términos de sesgo salvo en el decodificador del vocabulario. Activación GeGLU. Tamaños: base, 149 millones de parámetros y 22 capas; large, 395 millones y 28 capas" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/02/es/passport-dark.png" width="760" alt="El pasaporte de ModernBERT. Publicado en diciembre de 2024 por Answer.AI y LightOn. Tipo: codificador. Preentrenamiento: modelo de lenguaje enmascarado, con el 30% de los tokens enmascarados, en 2 billones de tokens de texto y código. La atención alterna capas globales y ventanas de 128 tokens. Posiciones rotatorias, 8192 tokens. LayerNorm antes de cada subcapa, sin términos de sesgo salvo en el decodificador del vocabulario. Activación GeGLU. Tamaños: base, 149 millones de parámetros y 22 capas; large, 395 millones y 28 capas" loading="lazy">

## Fuentes
{: id="references"}

1. {:#ref-1} Liu, Y., Ott, M., Goyal, N., Du, J., Joshi, M., Chen, D., Levy, O., Lewis, M., Zettlemoyer, L., & Stoyanov, V. (2019). [RoBERTa: a robustly optimized BERT pretraining approach](https://arxiv.org/abs/1907.11692). arXiv:1907.11692. <a class="ref-back" href="#cite-1" aria-label="Volver al texto">&#8617;</a>
2. {:#ref-2} Clark, K., Luong, M.-T., Le, Q. V., & Manning, C. D. (2020). [ELECTRA: pre-training text encoders as discriminators rather than generators](https://arxiv.org/abs/2003.10555). *ICLR 2020*. <a class="ref-back" href="#cite-2" aria-label="Volver al texto">&#8617;</a>
3. {:#ref-3} open-index (2026). [Open GitHub issues](https://huggingface.co/datasets/open-index/open-github-issues). Conjunto de datos en Hugging Face, licencia ODC-By. <a class="ref-back" href="#cite-3" aria-label="Volver al texto">&#8617;</a>
4. {:#ref-4} He, P., Liu, X., Gao, J., & Chen, W. (2020). [DeBERTa: decoding-enhanced BERT with disentangled attention](https://arxiv.org/abs/2006.03654). *ICLR 2021*. <a class="ref-back" href="#cite-4" aria-label="Volver al texto">&#8617;</a>
5. {:#ref-5} Microsoft Research, 2021. [microsoft.com](https://www.microsoft.com/en-us/research/blog/microsoft-deberta-surpasses-human-performance-on-the-superglue-benchmark/). <a class="ref-back" href="#cite-5" aria-label="Volver al texto">&#8617;</a>
6. {:#ref-6} Warner, B., Chaffin, A., Clavié, B., Weller, O., Hallström, O., Taghadouini, S., Gallagher, A., Biswas, R., Ladhak, F., Aarsen, T., Cooper, N., Adams, G., Howard, J., & Poli, I. (2024). [Smarter, better, faster, longer: a modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference](https://arxiv.org/abs/2412.13663). arXiv:2412.13663. <a class="ref-back" href="#cite-6" aria-label="Volver al texto">&#8617;</a>
7. {:#ref-7} Hugging Face, 2026. [huggingface.co](https://huggingface.co/models?sort=downloads). <a class="ref-back" href="#cite-7" aria-label="Volver al texto">&#8617;</a>
8. {:#ref-8} Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2018). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). *NAACL 2019*.
9. {:#ref-9} He, P., Gao, J., & Chen, W. (2021). [DeBERTaV3: improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing](https://arxiv.org/abs/2111.09543). *ICLR 2023*.
10. {:#ref-10} Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). [RoFormer: enhanced transformer with rotary position embedding](https://arxiv.org/abs/2104.09864). arXiv:2104.09864.
11. {:#ref-11} Shazeer, N. (2020). [GLU variants improve Transformer](https://arxiv.org/abs/2002.05202). arXiv:2002.05202.
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformer-architectures-01-bert/">← Lección 1. BERT desde cero, y por qué necesita una máscara</a> <a href="/blog/2026/transformer-architectures-03-search/">Lección 3. Búsqueda semántica, de Sentence-BERT a ColBERT →</a></p>

{% endraw %}
