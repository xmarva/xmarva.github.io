---
layout: post
lang: ru
permalink: /ru/blog/2026/transformer-architectures-06-modern/
title: "Современная LLM изнутри на примере Qwen3"
date: 2026-08-06 15:00:00
last_updated: 2026-11-08
description: "Что Mistral, Gemma и Qwen изменили после Llama и зачем. Группы запросов, скользящее окно, QK-norm, Qwen3-0.6B с нуля и LoRA для голосовых команд"
tags: [transformer-architectures, qwen3, gqa, sliding-window-attention, qk-norm, lora, llm, nlp]
categories: machine-learning
thumbnail: /assets/posts/arch/06/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/06/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Архитектуры трансформеров от BERT до диффузии</strong> · урок 6 из 15 · <a href="/teaching/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-06-modern-llms">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a06_modern.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">код на GitHub</a></p>

Дайте Llama 3.1 8B прочесть договор на 128 000 токенов. Прежде чем написать первое слово ответа, она уложит весь договор в память видеокарты: по ключу и значению на каждый токен, в каждой голове каждого из 32 слоёв.

Эта память называется KV-кэшем, и весит она больше самой модели. Раньше было хуже: у предшественницы той же ширины, Llama 2 7B, ключ и значение хранила каждая из 32 голов, и на токен уходило вчетверо больше памяти.

У Llama 3 одна такая пара приходится на четыре головы запросов. Приём называется вниманием с группами запросов (grouped-query attention), и моделей без него теперь почти никто не обучает.

Что сама Llama изменила в исходном трансформере, мы видели в уроке 5 первого курса: RMSNorm, вращательные позиции, SwiGLU. Здесь речь пойдёт о том, что придумали после неё, а собирать и испытывать будем Qwen3. Новшества пёстрые, но закономерность в них есть.

Откройте файл конфигурации любой открытой модели, вышедшей с 2023 года. Почти всё, чем она отличается от Llama, придумано против двух бед: когда модель пишет, ей не хватает памяти, а когда учится, её заносит.

От первой беды спасают группы запросов, скользящие окна и чередование локальных слоёв с глобальными. От второй — QK-norm и мягкий потолок (soft-capping), две скромные поправки, без которых внимание способно разнести обучение вдребезги.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/06/ru/hero-light.png" width="760" alt="После Llama блок декодера изменили в четырёх местах. Внимание с группами запросов отдаёт одну голову ключей и значений сразу нескольким головам запросов, и KV-кэш худеет. Скользящее окно ограничивает, как далеко назад видит локальный слой. QK-norm нормализует запросы и ключи перед скалярным произведением, а мягкий потолок прижимает оценки функцией tanh. Всё прочее в большинстве моделей досталось от Llama: RMSNorm перед каждой частью, вращательные позиции, полносвязная сеть SwiGLU" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/06/ru/hero-dark.png" width="760" alt="После Llama блок декодера изменили в четырёх местах. Внимание с группами запросов отдаёт одну голову ключей и значений сразу нескольким головам запросов, и KV-кэш худеет. Скользящее окно ограничивает, как далеко назад видит локальный слой. QK-norm нормализует запросы и ключи перед скалярным произведением, а мягкий потолок прижимает оценки функцией tanh. Всё прочее в большинстве моделей досталось от Llama: RMSNorm перед каждой частью, вращательные позиции, полносвязная сеть SwiGLU" loading="lazy">

**Что мы сделаем**

1. Прочтём конфигурации четырнадцати моделей, от Mistral 7B до gpt-oss, и выясним, что в них изменилось.
2. Напишем внимание с группами запросов, заставим головы обученной GPT-2 делиться ключами и значениями, оценим ущерб, а потом посчитаем KV-кэш каждой модели из таблицы.
3. Нарочно доведём маленькие трансформеры до срыва обучения, а потом удержим их с помощью QK-norm и мягкого потолка.
4. Напишем Qwen3 на PyTorch, загрузим в неё официальные веса Qwen3-0.6B и добьёмся тех же чисел, что у Hugging Face. После этого зададим модели одну задачу дважды: в первый раз пусть ответит с ходу, во второй поразмыслит вслух.
5. Навяжем Qwen3 скользящее окно, как у Mistral и Gemma, хотя её никогда к нему не приучали, и посмотрим, что она сохранит, а что растеряет.
6. С нуля напишем LoRA и научим модель на 0,6 млрд параметров превращать голосовые команды в JSON, по-английски и по-русски. Соперницей ей станет модель в семь раз больше.

**Что понадобится**: видеокарта. В Kaggle её включают в меню *Settings → Accelerator → GPU*, а в Colab в меню *Runtime → Change runtime type → T4 GPU*. Ноутбук скачает Qwen3-0.6B (1,5 ГБ), Qwen3-4B (8 ГБ), GPT-2 (550 МБ) и набор данных MASSIVE (40 МБ), обучит несколько маленьких моделей и два адаптера LoRA. На T4 всё вместе занимает около 70 минут.

## Подготовка
{: id="setup"}

Маленький вспомогательный пакет `tfs` рисует графики и плашки с токенами и знает, где запущен ноутбук: в Kaggle, в Colab или у вас на компьютере. Всё, чему учит урок, написано в самом ноутбуке.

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
import random
import re
import tarfile
import time
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file
from transformers import AutoTokenizer
# the reference implementations, for the checks
from transformers import AutoModelForCausalLM, GPT2LMHeadModel

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
HALF = torch.float16 if device == "cuda" else torch.float32  # 16-bit matmuls crawl on a CPU
assert device == "cuda" or SMOKE, "This lesson trains models and runs a 4B one: use a GPU"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Четырнадцать конфигураций
{: id="1-a-dozen-configs"}

К каждой модели на Hugging Face приложен файл `config.json`, несколько десятков строк. Из них видно, какой ширины модель, сколько в ней слоёв и голов и какими приёмами своего года она успела обзавестись.

Быстрее с архитектурой не познакомиться. Код у модели обычно общий с десятком других, а всё, чем она от них отличается, записано в конфигурации. Скачаем конфигурации четырнадцати моделей, вышедших с сентября 2023 года по август 2025-го.

Официальные репозитории Llama и Gemma даже конфигурацию отдают только тем, кто принял условия лицензии. Поэтому те же файлы мы возьмём из открытых копий Unsloth.

```python
MODELS = [  # repository, name, released; Llama and Gemma from Unsloth's public copies
    ("mistralai/Mistral-7B-v0.1", "Mistral 7B", "2023-09"),
    ("unsloth/gemma-2-9b", "Gemma 2 9B", "2024-06"),
    ("unsloth/Meta-Llama-3.1-8B", "Llama 3.1 8B", "2024-07"),
    ("unsloth/Llama-3.2-1B", "Llama 3.2 1B", "2024-09"),
    ("Qwen/Qwen2.5-7B", "Qwen2.5 7B", "2024-09"),
    ("allenai/OLMo-2-1124-7B", "OLMo 2 7B", "2024-11"),
    ("microsoft/phi-4", "Phi-4 14B", "2024-12"),
    ("mistralai/Mistral-Small-24B-Base-2501", "Mistral Small 24B", "2025-01"),
    ("unsloth/gemma-3-1b-pt", "Gemma 3 1B", "2025-03"),
    ("unsloth/gemma-3-27b-pt", "Gemma 3 27B", "2025-03"),
    ("Qwen/Qwen3-0.6B", "Qwen3 0.6B", "2025-04"),
    ("Qwen/Qwen3-8B", "Qwen3 8B", "2025-04"),
    ("HuggingFaceTB/SmolLM3-3B", "SmolLM3 3B", "2025-07"),
    ("openai/gpt-oss-20b", "gpt-oss 20B", "2025-08"),
]


def text_config(repo):
    with open(hf_hub_download(repo, "config.json")) as f:
        config = json.load(f)
    if "text_config" in config:  # a multimodal model keeps its language model here
        config = config["text_config"]
    if not config.get("head_dim"):
        config["head_dim"] = config["hidden_size"] // config["num_attention_heads"]
    return config


configs = {}
for repo, name, _ in MODELS:
    configs[name] = text_config(repo)
print(len(configs), "configs")
```

<pre class="tfs-printed" markdown="0"><code>14 configs</code></pre>

К таблице нужны три пояснения. Первое касается вида внимания: в некоторых моделях слою достаётся либо *глобальное*, по всему, что было раньше, либо *локальное*, по окну из последних сотен или тысяч токенов. Зачем слою смотреть в окно, расскажет раздел 7, а записывают вид внимания в конфигурациях тремя разными способами, и нашему коду придётся знать все три.

Второе касается приёмов из раздела 4. У мягкого потолка есть собственная настройка, `attn_logit_softcapping`, а вот QK-norm в конфигурации искать бесполезно: она вписана прямо в код модели. Типы моделей, у которых она есть, мы перечислим сами.

И третье: по конфигурациям Gemma не понять, общая ли матрица у входных и выходных эмбеддингов. Код Gemma связывает их по собственному почину, если не велено иначе.

```python
# model types whose attention normalises queries and keys
QK_NORM = {"qwen3", "olmo2", "gemma3_text"}


def layer_kinds(c):
    n = c["num_hidden_layers"]
    if c.get("layer_types"):
        return ["local" if kind == "sliding_attention" else "global"
                for kind in c["layer_types"]]
    if c.get("sliding_window_pattern"):  # Gemma 3: every sixth layer is global
        pattern = c["sliding_window_pattern"]
        return ["global" if (i + 1) % pattern == 0 else "local" for i in range(n)]
    if c["model_type"] == "gemma2":  # Gemma 2 alternates, starting with a local layer
        return ["local" if i % 2 == 0 else "global" for i in range(n)]
    if c.get("sliding_window") and c.get("use_sliding_window", True):
        return ["local"] * n
    return ["global"] * n


def attention_summary(c):
    kinds = layer_kinds(c)
    local = kinds.count("local")
    if local == 0:
        return "all global"
    if local == len(kinds):
        return f"all local, {c['sliding_window']}"
    return f"{local} local : {len(kinds) - local} global, {c['sliding_window']}"


def tied(c):  # Gemma's configs leave the key out, and Gemma's code ties by default
    return c.get("tie_word_embeddings", c["model_type"].startswith("gemma"))


rows = []
for _, name, released in MODELS:
    c = configs[name]
    rows.append({
        "model": name,
        "released": released,
        "layers": c["num_hidden_layers"],
        "width": c["hidden_size"],
        "query heads": c["num_attention_heads"],
        "KV heads": c["num_key_value_heads"],
        "head size": c["head_dim"],
        "attention": attention_summary(c),
        "QK-norm": "yes" if c["model_type"] in QK_NORM else "",
        "soft-cap": c.get("attn_logit_softcapping") or "",
        "vocabulary": c["vocab_size"],
        "tied": "yes" if tied(c) else "",
    })
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">released</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">layers</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">width</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">query heads</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">KV heads</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">head size</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">attention</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">QK-norm</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">soft-cap</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">vocabulary</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">tied</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Mistral 7B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2023-09</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all local, 4096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Gemma 2 9B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2024-06</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3,584</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">21 local : 21 global, 4096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Llama 3.1 8B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2024-07</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all global</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128,256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Llama 3.2 1B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2024-09</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all global</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128,256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen2.5 7B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2024-09</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3,584</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all global</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">152,064</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">OLMo 2 7B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2024-11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all global</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100,352</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Phi-4 14B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2024-12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5,120</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all global</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100,352</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Mistral Small 24B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2025-01</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5,120</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all global</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">131,072</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Gemma 3 1B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2025-03</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,152</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">22 local : 4 global, 512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">262,144</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Gemma 3 27B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2025-03</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">62</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5,376</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">52 local : 10 global, 1024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">262,208</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3 0.6B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2025-04</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all global</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">151,936</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3 8B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2025-04</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all global</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">151,936</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">SmolLM3 3B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2025-07</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all global</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128,256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gpt-oss 20B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2025-08</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,880</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">12 local : 12 global, 128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">201,088</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td></tr></tbody></table></div>

Прочтите таблицу по столбцам, и из неё сложится история двух лет.

По-настоящему модели расходятся в столбце *KV heads*, где стоит число голов ключей и значений. Столько же, сколько голов запросов, их осталось только у OLMo 2. У остальных одна голова ключей и значений обслуживает от двух до восьми голов запросов, а Gemma 3 1B дошла до крайности: на все четыре головы запросов у неё одна такая голова. Это и есть внимание с группами запросов, ему посвящён раздел 3.

*Head size*, размер головы, раньше получали делением ширины модели на число голов. С Qwen3 0.6B деление не сходится, потому что шестнадцать голов по 128 дают запросам ширину 2048, а сама модель шириной всего 1024. Ширина внимания стала отдельной настройкой. Выбирают её с оглядкой на быстрые реализации внимания и на KV-кэш, а остальные размеры ей больше не указ.

В столбце *attention* виден второй способ сберечь память: локальные слои. У Mistral 7B локальными были все до единого, с окном в 4096 токенов. В более поздней версии v0.3 и в Mistral Small внимание снова глобальное повсюду, а в Ministral 8B маятник качнулся обратно, и локальными там сделали три слоя из каждых четырёх.

Gemma 2 чередует слои через один, Gemma 3 оставила глобальным каждый шестой, а gpt-oss опять чередует через один, причём окно у неё всего 128 токенов.

Столбцы *QK-norm* и *soft-cap* отмечают приёмы из раздела 4, которые не дают обучению сорваться. Gemma 2 прижимала оценки к потолку, а Gemma 3, OLMo 2 и Qwen3 предпочли нормализовать запросы и ключи.

*Vocabulary*, словарь, вырос с 32 000 токенов у первой Mistral до 262 000 с лишним у Gemma 3. Языков стало больше, на предложение уходит меньше токенов, зато в маленькой модели словарь съедает изрядную долю всех параметров. Поэтому маленькие модели часто *связывают* (tie) входные и выходные эмбеддинги: одна матрица работает на обоих концах. Gemma связывает их при любом размере.

Кое-что в таблицу не поместилось. SmolLM3 отключает вращательные позиции в каждом четвёртом слое, и такие слои видят токены безо всяких позиций. Gemma 3 27B делит оценки на корень из 168 (столько выходит, если ширину всей модели поделить на число голов), хотя размер головы у неё 128. А основание RoPE, число, от которого зависит самое медленное вращение, выросло с 10 000 у Mistral 7B до 100 миллионов у Mistral Small. Важно оно на длинном контексте, и до него мы доберёмся в уроке 9.

```python
print("SmolLM3 layers with rotary positions (1) and without (0):")
print(configs["SmolLM3 3B"]["no_rope_layers"])
gemma = configs["Gemma 3 27B"]
print("Gemma 3 27B scales scores by 1/sqrt of", gemma["query_pre_attn_scalar"],
      "with heads of", gemma["head_dim"])
for name in ["Mistral 7B", "Mistral Small 24B", "Llama 3.1 8B", "Qwen3 8B"]:
    print(f"{name}: RoPE base {configs[name]['rope_theta']:,.0f}")
```

<pre class="tfs-printed" markdown="0"><code>SmolLM3 layers with rotary positions (1) and without (0):
[1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0]
Gemma 3 27B scales scores by 1/sqrt of 168 with heads of 128
Mistral 7B: RoPE base 10,000
Mistral Small 24B: RoPE base 100,000,000
Llama 3.1 8B: RoPE base 500,000
Qwen3 8B: RoPE base 1,000,000</code></pre>

## 2. Один блок на всех
{: id="2-the-decoder-block-they-share"}

Если отвлечься от настроек, все четырнадцать моделей окажутся вариантами одной машины, той самой, которую мы шаг за шагом собирали в [уроке 5 первого курса](https://modelsofmind.com/blog/2026/transformers-from-scratch-05-llama/). Это стопка блоков декодера, и в каждом стоят внимание и полносвязная сеть с вентилем (gate), а в обход обоих проложены остаточные связи. Позиции вращательные, их вносят поворотом запросов и ключей, нормализацией заведует RMSNorm, а смещений (bias) в большинстве моделей нет вовсе.

Большинство, как и Llama, ставит нормализацию перед вниманием и перед полносвязной сетью, а в вентиле держит SiLU. OLMo 2 вместо входов обеих частей нормализует их выходы. Gemma 2 и 3 нормализуют сразу и входы, и выходы, а в вентиль ставят GELU. В gpt-oss место полносвязной сети заняла смесь экспертов, о которой расскажет урок 7.

У GPT-2 из урока 4 были LayerNorm, выученные позиции и GELU. До наших дней из её блока дожили только остаточный поток, каузальная маска и, в большинстве моделей, нормализация перед каждой частью.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/06/ru/skeleton-light.png" width="760" alt="По дороге от GPT-2 к Qwen3 в блоке декодера заменили почти всё. Слева GPT-2 из четвёртого урока: LayerNorm, внимание, на вход которому приходят токены с прибавленными к ним выученными векторами позиций, снова LayerNorm, полносвязная сеть с GELU и смещения в каждом слое. Справа Qwen3: RMSNorm, внимание с вращательными позициями и группами запросов, снова RMSNorm и полносвязная сеть SwiGLU из трёх матриц, а смещений нет. Всё, что меняет этот урок, происходит внутри внимания, оно выделено фиолетовым" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/06/ru/skeleton-dark.png" width="760" alt="По дороге от GPT-2 к Qwen3 в блоке декодера заменили почти всё. Слева GPT-2 из четвёртого урока: LayerNorm, внимание, на вход которому приходят токены с прибавленными к ним выученными векторами позиций, снова LayerNorm, полносвязная сеть с GELU и смещения в каждом слое. Справа Qwen3: RMSNorm, внимание с вращательными позициями и группами запросов, снова RMSNorm и полносвязная сеть SwiGLU из трёх матриц, а смещений нет. Всё, что меняет этот урок, происходит внутри внимания, оно выделено фиолетовым" loading="lazy">

Менять остаётся только подробности внимания, и обе беды метят как раз туда. Разберём их в том порядке, в каком с ними сталкивается хозяин модели: сначала генерация, где кончается память, потом обучение, где кончается устойчивость.

## 3. Внимание с группами запросов
{: id="3-grouped-query-attention"}

Генерация текста нагружает видеокарту довольно нелепо. Ради одного токена модель умножает один-единственный вектор на каждую матрицу весов, какая у неё есть, и оглядывается на все предыдущие токены.

Сами умножения пустяковые, дорого обходится подвоз чисел. Ради каждого нового токена приходится один раз прочесть из памяти все веса, но этот расход хотя бы делится на весь батч. А KV-кэш у каждой последовательности свой, и делить этот расход не с кем.

Ноам Шазир сказал об этом прямо ещё в 2019 году: пошаговый инференс «часто идёт медленно, потому что большие тензоры „ключей“ и „значений“ раз за разом загружаются из памяти и съедают её пропускную способность»<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Shazeer, N. (2019). Fast Transformer decoding: one write-head is all you need. arXiv:1911.02150.">1</a>]</sup>.

На один токен в кэше приходятся ключ и значение, по $$d_h$$ чисел в каждом. Такая пара есть у каждой из $$n_{kv}$$ голов в каждом из $$L$$ слоёв, а число занимает $$b$$ байтов. Итого:

$$\text{байтов KV на токен} = 2 \cdot L \cdot n_{kv} \cdot d_h \cdot b.$$

В исходном трансформере у каждой головы запросов были собственные ключи и значения, то есть $$n_{kv} = n_h$$. Шазир предложил *внимание со многими запросами* (multi-query attention, MQA): головы запросов остаются на месте, а голова ключей и значений у них одна на всех, $$n_{kv} = 1$$. Кэш сократился во столько раз, сколько было голов, декодирование ускорилось, а цену Шазир назвал скромную: качество «ухудшается лишь слегка». Авторы следующей идеи выразились не так ласково: MQA «может привести к ухудшению качества и неустойчивости обучения».

В 2023 году команда Google предложила золотую середину, *внимание с группами запросов* (GQA). Головы запросов, а их $$n_h$$, делят на $$n_{kv}$$ групп, и каждая группа получает одну голову ключей и значений<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., &amp; Sanghai, S. (2023). GQA: training generalized multi-query Transformer models from multi-head checkpoints. EMNLP 2023.">2</a>]</sup>. Приговор авторов: GQA «по качеству близко к вниманию со многими головами, а по скорости сравнимо с MQA».

<img class="tfs-figure tfs-light" src="/assets/posts/arch/06/ru/gqa-light.png" width="760" alt="Три способа раздать ключи и значения восьми головам запросов. При обычном внимании со многими головами (MHA) у каждой головы запросов своя голова ключей и значений, всего их восемь. При GQA головы запросов разбиты на четыре группы по две, и каждой группе достаётся одна голова ключей и значений. При MQA все восемь голов запросов читают одну. Внизу в одном масштабе показан KV-кэш на токен: восемь единиц, четыре и одна" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/06/ru/gqa-dark.png" width="760" alt="Три способа раздать ключи и значения восьми головам запросов. При обычном внимании со многими головами (MHA) у каждой головы запросов своя голова ключей и значений, всего их восемь. При GQA головы запросов разбиты на четыре группы по две, и каждой группе достаётся одна голова ключей и значений. При MQA все восемь голов запросов читают одну. Внизу в одном масштабе показан KV-кэш на токен: восемь единиц, четыре и одна" loading="lazy">

В коде делёжка почти незаметна: прежде чем считать оценки, каждую голову ключей и значений повторяют для всех голов запросов её группы. Голова запросов $$h$$ читает голову ключей и значений $$\lfloor h / g \rfloor$$, где $$g = n_h / n_{kv}$$ — размер группы.

```python
def grouped_attention(q, k, v, mask):
    group = q.shape[1] // k.shape[1]  # query heads per key-value head
    k = k.repeat_interleave(group, dim=1)  # heads 0..g-1 read key-value head 0, and so on
    v = v.repeat_interleave(group, dim=1)
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    scores = scores.masked_fill(~mask, float("-inf"))
    return scores.softmax(dim=-1) @ v


q = torch.randn(1, 8, 5, 16)  # batch, query heads, tokens, head size
k = torch.randn(1, 2, 5, 16)  # two key-value heads: groups of four
v = torch.randn(1, 2, 5, 16)
mask = torch.ones(5, 5, dtype=torch.bool).tril()
ours = grouped_attention(q, k, v, mask)
reference = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
print("output", tuple(ours.shape))
print("max difference from PyTorch's GQA:", (ours - reference).abs().max().item())
```

<pre class="tfs-printed" markdown="0"><code>output (1, 8, 5, 16)
max difference from PyTorch&#x27;s GQA: 2.384185791015625e-07</code></pre>

Копии мы делаем только для наглядности. Быстрые реализации внимания вроде FlashAttention читают общую голову прямо на месте, ради этого всё и затевалось: в группе из $$g$$ голов каждый ключ и каждое значение, один раз прочитанные из памяти, служат сразу $$g$$ головам запросов. Кэш становится в $$g$$ раз меньше, *и* каждый его байт приносит в $$g$$ раз больше пользы.

Нельзя ли взять готовую модель и просто велеть её головам делиться ключами и значениями? Эйнсли с соавторами так и поступили. Правда, преобразованную модель они потом ещё доучивали, потратив 5 % вычислений исходного предобучения, и на то была причина.

Повторим преобразование на самой маленькой GPT-2, у которой двенадцать слоёв по двенадцать голов, а доучивать её не станем. Внутри каждой группы заменим проекции ключей и значений у каждой головы средним по группе (в статье о GQA этот способ оказался лучшим) и измерим потерю на тексте из Википедии, которого модель никогда не видела.

```python
gpt2 = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").to(device).eval()
gpt2_tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
WIKITEXT = "Salesforce/wikitext"
path = hf_hub_download(WIKITEXT, "wikitext-103-raw-v1/test-00000-of-00001.parquet",
                       repo_type="dataset")
wiki = "".join(pd.read_parquet(path)["text"].tolist())
wiki_ids = gpt2_tok(wiki[:200_000]).input_ids[:8 * 1024]
wiki_batch = torch.tensor(wiki_ids, device=device).view(8, 1024)
original = {name: value.clone() for name, value in gpt2.state_dict().items()}


def share_heads(model, kv_heads):
    d = model.config.n_embd
    heads = model.config.n_head
    size = heads // kv_heads  # query heads per group
    for block in model.transformer.h:
        weight = block.attn.c_attn.weight.data  # columns: queries | keys | values
        bias = block.attn.c_attn.bias.data
        for part in [1, 2]:  # keys, then values
            columns = slice(part * d, (part + 1) * d)
            w = weight[:, columns].view(d, heads, d // heads)
            b = bias[columns].view(heads, d // heads)
            for g in range(kv_heads):
                group = slice(g * size, (g + 1) * size)
                w[:, group] = w[:, group].mean(dim=1, keepdim=True)
                b[group] = b[group].mean(dim=0, keepdim=True)


shared = []
for kv_heads in [12, 6, 4, 3, 2, 1]:
    gpt2.load_state_dict(original)
    share_heads(gpt2, kv_heads)
    with torch.no_grad():
        loss = gpt2(wiki_batch, labels=wiki_batch).loss.item()
    shared.append({"key-value heads": kv_heads, "query heads per group": 12 // kv_heads,
                   "loss": loss, "perplexity": math.exp(loss)})
table(pd.DataFrame(shared))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">key-value heads</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">query heads per group</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">loss</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">perplexity</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.49</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32.65</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">728.08</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.93</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,025.99</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,238.80</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.02</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,113.92</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,342.50</td></tr></tbody></table></div>

Делиться модель не умеет. Пока у каждой головы ключи и значения свои, GPT-2 читает Википедию не хуже, чем всегда.

Но стоит вдвое сократить число голов ключей и значений, и перплексия (экспонента потери) подскакивает больше чем на порядок, а дальше, сколько голов ни убирай, остаётся примерно такой же скверной. Каждая голова обученной модели выучила собственные ключи и значения, и среднее по группе не подходит ни одной.

Поэтому дорог две. Либо модель с самого начала обучают с группами запросов, как Llama 3 и большинство моделей после неё, либо преобразуют готовую и обучают ещё раз.

Посчитаем, сколько памяти выгадала каждая модель из раздела 1. Возьмём KV-кэш одной последовательности из 32 768 токенов в 16-битных числах и сравним с тем, какой понадобился бы, будь у каждой головы запросов своя голова ключей и значений. Локальный слой хранит только своё окно, мы учли и это, а подробности ждут в разделе 7.

```python
def kv_cache_bytes(c, tokens, kv_heads=None, windows=True):
    if kv_heads is None:
        kv_heads = c["num_key_value_heads"]
    total = 0
    for kind in layer_kinds(c):
        local = windows and kind == "local"
        kept = min(tokens, c["sliding_window"]) if local else tokens
        total += 2 * kept * kv_heads * c["head_dim"] * 2  # keys and values, 2 bytes each
    return total


context = 32_768
names = [name for _, name, _ in MODELS]
actual = [kv_cache_bytes(configs[n], context) / 1e9 for n in names]
full = []
for n in names:
    every_head = configs[n]["num_attention_heads"]
    full.append(kv_cache_bytes(configs[n], context, every_head, windows=False) / 1e9)
fig, ax = plt.subplots(figsize=(7.6, 5.2))
y = np.arange(len(names))
ax.barh(y, full, color=COLORS["grid"],
        label="a key-value head for every query head, all global")
ax.barh(y, actual, color=COLORS["att"], label="as configured")
for k in range(len(names)):
    ax.text(actual[k] + 0.4, k, f"{actual[k]:.1f} GB", va="center",
            color=COLORS["muted"], fontsize=9)
ax.set_yticks(y, names)
ax.invert_yaxis()
ax.set_xlabel(f"KV cache of one sequence of {context:,} tokens, GB")
ax.set_title("What grouped queries and local layers save")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
ax.grid(axis="x")
ax.grid(axis="y", visible=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/06/ru/output-01.png" alt="Сколько памяти экономят группы запросов и локальные слои. Серым показан KV-кэш, каким он был бы, если бы у каждой головы запросов была своя голова ключей и значений, а все слои были глобальными, фиолетовым показан настоящий, по конфигурации. OLMo 2 не экономит ничего, кэш у неё занимает 17,2 ГБ, у Llama 3.1 8B остаётся 4,3 ГБ, у gpt-oss 20B 0,8 ГБ, у Mistral 7B 0,5 ГБ" loading="lazy">

По серым полосам видно, во что обошлись бы эти модели без обеих уловок. Одни только группы запросов сокращают кэш во столько раз, сколько голов в группе, от двух до восьми. Локальные слои урезают его ещё сильнее: у Gemma 3 и gpt-oss почти всё, что осталось, приходится на глобальные.

Больше всех памяти под кэш требует OLMo 2: на каждую голову запросов у неё своя голова ключей и значений, а локальных слоёв нет. При этом сама модель далеко не самая крупная.

Осталось проверить слова, с которых начался урок. Сравним кэш Llama 3.1 8B при полном контексте в 131 072 токена с её же весами, то и другое в 16-битных числах.

```python
llama = configs["Llama 3.1 8B"]
metadata = HfApi().get_safetensors_metadata("unsloth/Meta-Llama-3.1-8B")
llama_params = sum(metadata.parameter_count.values())
print(f"weights: {llama_params * 2 / 1e9:.1f} GB")
print(f"KV cache at 131,072 tokens: {kv_cache_bytes(llama, 131_072) / 1e9:.1f} GB")
print(f"the same with a key-value head per query head: "
      f"{kv_cache_bytes(llama, 131_072, llama['num_attention_heads']) / 1e9:.1f} GB")
```

<pre class="tfs-printed" markdown="0"><code>weights: 16.1 GB
KV cache at 131,072 tokens: 17.2 GB
the same with a key-value head per query head: 68.7 GB</code></pre>

## 4. Как удержать обучение от срыва
{: id="4-training-stability-qk-norm-and-soft-capping"}

Вторая беда настигает модель во время обучения, причём поздно, когда деньги уже потрачены. В 2023 году команда Google наращивала Vision Transformer до 22 млрд параметров и увидела, как модель на 8 млрд после нескольких тысяч шагов пошла вразнос.

Виноваты были оценки внимания. Они росли без удержу, и softmax от них вырождался в one-hot вектор, где среди нулей стоит одна единица. Каждая голова глядела только на один токен, энтропия её внимания падала почти до нуля, и потеря поползла вверх<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Dehghani, M., Djolonga, J., Mustafa, B., et al. (2023). Scaling vision Transformers to 22 billion parameters. ICML 2023.">3</a>]</sup>.

Откуда берётся такой рост, видно из формулы. Оценка запроса $$i$$ для ключа $$j$$ равна

$$s_{ij} = \frac{q_i \cdot k_j}{\sqrt{d_h}}, \qquad q_i = W_Q x_i, \quad k_j = W_K x_j.$$

И $$q$$, и $$k$$ растут вместе со своими матрицами весов. Если обучение увеличит каждую из матриц $$W_Q$$ и $$W_K$$ в $$c$$ раз, оценки вырастут в $$c^2$$ раз. До поры до времени softmax такой рост терпит, а потом срывается: умножьте оценки 1, 2 и 3 на 30, и почти весь вес достанется самой большой. После этого градиент через softmax пропадает для всех остальных ключей, и голове, которая схлопнулась на одном токене, обратной дороги нет.

В таблице из раздела 1 есть два лекарства. *QK-norm* нормализует каждый запрос и каждый ключ перед скалярным произведением. Это та же RMSNorm, что и всюду в модели, только со своим выученным масштабом $$g$$.

Qwen3 и Gemma 3 применяют её к вектору каждой головы по отдельности, а масштаб у всех голов слоя общий. OLMo 2 нормализует всю проекцию разом.

$$\hat q = g_q \odot \frac{q}{\text{rms}(q)}, \qquad \hat k = g_k \odot \frac{k}{\text{rms}(k)},$$

$$s_{ij} = \frac{\hat q_i \cdot \hat k_j}{\sqrt{d_h}}.$$

Теперь до умножения на масштаб $$\lVert \hat q \rVert = \sqrt{d_h}$$, и вырасти оценка может, только если обучение увеличит сами $$g_q$$ и $$g_k$$, а это дело медленное и у всех на виду. Gemma 2 лечили иначе, *мягким потолком*. Пока оценки малы, он их не трогает, а большие плавно пригибает к пределу $$c$$:

$$s \;\leftarrow\; c \cdot \tanh\!\left(\frac{s}{c}\right).$$

В Gemma 2 взяли $$c = 50$$ для внимания и $$c = 30$$ для итоговых логитов, то есть оценок, которые модель ставит токенам словаря<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Gemma Team (2024). Gemma 2: improving open language models at a practical size. arXiv:2408.00118.">4</a>]</sup>.

```python
s = np.linspace(-150, 150, 601)
fig, ax = plt.subplots(figsize=(6.4, 3.2))
ax.plot(s, s, color=COLORS["line"], linestyle="--", label="no cap")
ax.plot(s, 50 * np.tanh(s / 50), color=COLORS["att"],
        label="50 · tanh(s / 50), Gemma 2's attention")
ax.plot(s, 30 * np.tanh(s / 30), color=COLORS["dec"],
        label="30 · tanh(s / 30), its final logits")
ax.set_ylim(-80, 80)
ax.set_xlabel("score before the cap")
ax.set_ylabel("score after")
ax.set_title("Soft-capping bends large scores towards a ceiling")
ax.legend(frameon=False, loc="upper left")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/06/ru/output-02.png" alt="Мягкий потолок плавно пригибает большие оценки. Пунктиром показаны оценки без потолка, фиолетовым 50 · tanh(s / 50), как во внимании Gemma 2, малиновым 30 · tanh(s / 30), как в её итоговых логитах" loading="lazy">

В Gemma 3 от мягкого потолка отказались: «вместо soft-capping из Gemma 2 мы ставим QK-norm»<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Gemma Team (2025). Gemma 3 technical report. arXiv:2503.19786.">5</a>]</sup>. Замена не равноценная. Потолок ограничивает только саму оценку, а QK-norm берётся за векторы, из которых она складывается, и вдобавок оставляет модели выученный масштаб: пусть сама решает, насколько острым быть вниманию.

Чтобы увидеть срыв своими глазами, 8 млрд параметров не нужны. Уортсман с соавторами показали, что те же неустойчивости «возникают и в маленьких моделях, если обучать их с высокой скоростью»<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Wortsman, M., Liu, P. J., Xiao, L., et al. (2023). Small-scale proxies for large-scale Transformer training instabilities. ICLR 2024.">6</a>]</sup>. Так катастрофа ценой в миллионы превращается в опыт, который укладывается в полчаса.

Ниже описан маленький трансформер современного склада, шесть слоёв шириной 384, который читает Википедию байт за байтом. У его внимания есть переключатель: обычное, с QK-norm или с мягким потолком на 50. Оценки он считает сам, без готовой функции, чтобы по ходу обучения мы могли записывать самую большую в каждом слое.

```python
class Norm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)


def rope_rotate(x, theta=10000.0):
    t, d = x.shape[-2], x.shape[-1]
    inv_freq = 1.0 / theta ** (torch.arange(0, d, 2, device=x.device).float() / d)
    angles = torch.arange(t, device=x.device).float()[:, None] * inv_freq
    angles = torch.cat([angles, angles], dim=-1)
    half = d // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * angles.cos() + rotated * angles.sin()


class TinyAttention(nn.Module):
    def __init__(self, d, heads, variant):
        super().__init__()
        self.heads, self.head_dim, self.variant = heads, d // heads, variant
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d, bias=False)
        if variant == "QK-norm":
            self.q_norm = Norm(self.head_dim)
            self.k_norm = Norm(self.head_dim)
        self.peak = 0.0

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, self.head_dim).unbind(dim=2)
        if self.variant == "QK-norm":
            q, k = self.q_norm(q), self.k_norm(k)
        q = rope_rotate(q.transpose(1, 2))
        k = rope_rotate(k.transpose(1, 2))
        v = v.transpose(1, 2)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.head_dim)
        causal = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()
        self.peak = scores.detach().masked_fill(~causal, 0).abs().amax()
        if self.variant == "soft-cap":
            scores = 50 * torch.tanh(scores / 50)
        weights = scores.masked_fill(~causal, float("-inf")).softmax(dim=-1)
        return self.out((weights @ v).transpose(1, 2).reshape(b, t, d))


class TinyBlock(nn.Module):
    def __init__(self, d, heads, variant):
        super().__init__()
        self.norm1, self.norm2 = Norm(d), Norm(d)
        self.attention = TinyAttention(d, heads, variant)
        hidden = 1024
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        h = self.norm2(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class TinyLM(nn.Module):
    def __init__(self, variant, d=384, layers=6, heads=6):
        super().__init__()
        self.embed = nn.Embedding(256, d)  # one row per byte
        self.blocks = nn.ModuleList([TinyBlock(d, heads, variant) for _ in range(layers)])
        self.norm = Norm(d)
        self.head = nn.Linear(d, 256, bias=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)

    def forward(self, x):
        h = self.embed(x)
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm(h))
```

Цикл обучения взят из урока 4: AdamW, разогрев, косинусное затухание, обрезка градиента до нормы 1. Крутить мы будем только одну ручку, наибольшую (peak) скорость обучения.

```python
def wiki_bytes(split):
    name = f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet"
    path = hf_hub_download(WIKITEXT, name, repo_type="dataset")
    text = "".join(pd.read_parquet(path)["text"].tolist())
    return torch.tensor(list(text.encode("utf-8")), dtype=torch.long)


train_bytes, valid_bytes = wiki_bytes("train"), wiki_bytes("validation")
STEPS = 30 if SMOKE else 600


def batch_of(data, generator, batch=32, length=256):
    starts = torch.randint(0, len(data) - length - 1, (batch,), generator=generator)
    x = torch.stack([data[s:s + length] for s in starts])
    y = torch.stack([data[s + 1:s + length + 1] for s in starts])
    return x.to(device), y.to(device)


def train_tiny(variant, peak_lr, steps=STEPS, warmup=100):
    torch.manual_seed(0)
    model = TinyLM(variant).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.95),
                                  weight_decay=0.0)
    generator = torch.Generator().manual_seed(0)
    history = []
    for step in range(steps):
        if step < warmup:
            lr = peak_lr * (step + 1) / warmup
        else:
            progress = (step - warmup) / max(steps - warmup, 1)
            lr = peak_lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = batch_of(train_bytes, generator)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % 5 == 0:
            peak = max(float(block.attention.peak) for block in model.blocks)
            history.append({"step": step, "loss": loss.item(), "peak score": peak})
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        losses = [F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
                  for x, y in [batch_of(valid_bytes, generator) for _ in range(10)]]
    return pd.DataFrame(history), float(np.mean(losses))
```

```python
RATES = [3e-3, 3e-2] if SMOKE else [1e-3, 1e-2, 1e-1]
SHOWN = RATES[1]  # the rate whose run the right-hand plot follows
VARIANTS = ["plain", "QK-norm", "soft-cap"]
runs = {}
start = time.time()
for variant in VARIANTS:
    for rate in RATES:
        runs[variant, rate] = train_tiny(variant, rate)
print(f"{len(runs)} runs in {time.time() - start:.0f} s")
results = [{"attention": v, "peak learning rate": r, "validation loss": runs[v, r][1]}
           for v in VARIANTS for r in RATES]
table(pd.DataFrame(results).pivot(index="peak learning rate", columns="attention",
                                  values="validation loss").reset_index(), digits=3)
```

<pre class="tfs-printed" markdown="0"><code>9 runs in 1565 s</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">peak learning rate</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">QK-norm</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">plain</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">soft-cap</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.001</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.380</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.428</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.428</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.010</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.440</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.994</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.570</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.622</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.692</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.447</td></tr></tbody></table></div>

```python
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
for variant, color in zip(VARIANTS, [COLORS["dec"], COLORS["enc"], COLORS["att"]]):
    finals = [runs[variant, rate][1] for rate in RATES]
    axes[0].plot(RATES, finals, marker="o", color=color, label=variant)
    history = runs[variant, SHOWN][0]
    axes[1].plot(history["step"], history["peak score"], color=color, label=variant)
axes[0].set_xscale("log")
axes[0].set_xlabel("peak learning rate")
axes[0].set_ylabel("validation loss, nats per byte")
axes[0].set_title("Final loss against learning rate")
axes[1].set_yscale("log")
axes[1].set_xlabel("step")
axes[1].set_ylabel("largest attention score")
axes[1].set_title(f"The largest score at a learning rate of {SHOWN:g}")
axes[0].legend(frameon=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/06/ru/output-03.png" alt="QK-norm держит в узде и потерю, и оценки внимания. Слева итоговая валидационная потеря при трёх скоростях обучения: у обычной модели она поднимается от 1,43 до 2,69, у модели с мягким потолком от 1,43 до 2,45, у модели с QK-norm от 1,38 до 1,62. Справа самая большая оценка внимания при скорости обучения 0,01: у обычной модели она доходит примерно до 8 тысяч, у модели с мягким потолком до тысячи с небольшим, у модели с QK-norm не достигает и 20" loading="lazy">

На самой маленькой скорости обучения три модели финишируют почти вровень. Прибавьте скорость, и они расходятся. У обычной модели потеря растёт быстрее всех. Мягкий потолок сдерживает её на средней скорости, а на самой высокой почти бессилен. Модель с QK-norm перемену едва замечает, да и на самой низкой скорости она чуть лучше остальных.

Почему так, видно на правом графике. В обычной модели самая большая оценка за первую пару сотен шагов вырастает на порядки и там остаётся, так что softmax выдаёт почти чистый one-hot. С QK-norm она не поднимается выше двух десятков.

В модели с мягким потолком исходные оценки тоже улетают далеко за 50, пусть и не так далеко, как в обычной, а потолок лишь прижимает их на входе в softmax. За потолком tanh плоский, и градиента назад он почти не пропускает.

## 5. Qwen3 на PyTorch
{: id="5-qwen3-in-pytorch"}

Qwen3 — семейство из восьми моделей, от 0,6 до 235 млрд параметров, которое команда Qwen из Alibaba выпустила в апреле 2025 года. Шесть моделей плотные, то есть обычные, две построены на смеси экспертов, и все вышли под лицензией Apache 2.0. Обучали их на 36 триллионах токенов, на 119 языках и диалектах<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Qwen Team (2025). Qwen3 technical report. arXiv:2505.09388.">7</a>]</sup>.

Плотные модели отчёт описывает двумя фразами. Из первой следует, что внимание с группами запросов, SwiGLU, вращательные позиции и RMSNorm перед каждой частью достались им от Qwen2.5. Вторая сообщает, что нового: «мы убираем смещения в QKV, которые были в Qwen2 […], и добавляем в механизм внимания QK-Norm […], чтобы обучение Qwen3 шло устойчиво». Этим отличие от общего блока из раздела 2 и исчерпывается, а все детали у нас уже на столе.

Самая маленькая, Qwen3-0.6B, помещается в телефон и легко работает на T4. Вот её конфигурация:

```python
REPO = "Qwen/Qwen3-0.6B"
config = text_config(REPO)
keys = ["hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
        "head_dim", "intermediate_size", "vocab_size", "rope_theta", "rms_norm_eps",
        "tie_word_embeddings"]
for key in keys:
    print(f"{key:22} {config[key]}")
```

<pre class="tfs-printed" markdown="0"><code>hidden_size            1024
num_hidden_layers      28
num_attention_heads    16
num_key_value_heads    8
head_dim               128
intermediate_size      3072
vocab_size             151936
rope_theta             1000000
rms_norm_eps           1e-06
tie_word_embeddings    True</code></pre>

Нормализует здесь RMSNorm, причём в 32-битных числах, в каком бы формате ни хранилась модель: так поступает и код Qwen. Один и тот же класс пригодится дважды, для остаточного потока и, уже на векторах из 128 чисел, для запросов и ключей.

```python
class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)
```

Вращательные позиции те же, что в уроке 5 первого курса, но записаны так, как привыкли веса Qwen. Чередующихся пар здесь нет: вектор делится на две половины, и измерение $$i$$ вращается вместе с измерением $$i + d_h/2$$. При основании в миллион самая медленная пара делает один оборот за несколько миллионов токенов. Таблицы косинусов и синусов считаем один раз за проход, для позиций каждой строки батча.

```python
def rope_tables(positions, head_dim, theta):
    exponents = torch.arange(0, head_dim, 2, device=positions.device).float() / head_dim
    inv_freq = 1.0 / theta ** exponents
    angles = positions.float()[..., None] * inv_freq
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos()[:, None], angles.sin()[:, None]  # shaped to broadcast over heads


def rotate(x, cos, sin):
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos.to(x.dtype) + rotated * sin.to(x.dtype)
```

Во внимании сходятся разделы 3 и 4. Голов запросов здесь 16, голов ключей и значений 8, в каждой по 128 чисел, так что на одну голову ключей и значений приходятся две головы запросов. QK-norm стоит после проекции и до вращения: одна нормализация на все головы запросов, другая на все головы ключей.

В кэше лежат ключи и значения 8 голов, ещё не повторённые: на этом группы запросов и экономят память. Повторяют их уже на пороге самого внимания. Считает его `scaled_dot_product_attention` из PyTorch, а эта функция на видеокарте обычно запускает слитую (fused) реализацию, которая никогда не выписывает матрицу оценок целиком.

```python
class Cache:
    def __init__(self):
        self.k = None
        self.v = None

    def add(self, k, v):
        if self.k is not None:
            k = torch.cat([self.k, k], dim=2)
            v = torch.cat([self.v, v], dim=2)
        self.k, self.v = k, v
        return k, v


class Attention(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config["hidden_size"]
        self.heads = config["num_attention_heads"]
        self.kv_heads = config["num_key_value_heads"]
        self.head_dim = config["head_dim"]
        self.q_proj = nn.Linear(d, self.heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d, self.kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, d, bias=False)
        self.q_norm = RMSNorm(self.head_dim, config["rms_norm_eps"])
        self.k_norm = RMSNorm(self.head_dim, config["rms_norm_eps"])

    def forward(self, x, cos, sin, mask, cache=None):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim)
        k = self.k_proj(x).view(b, t, self.kv_heads, self.head_dim)
        v = self.v_proj(x).view(b, t, self.kv_heads, self.head_dim)
        q = rotate(self.q_norm(q).transpose(1, 2), cos, sin)
        k = rotate(self.k_norm(k).transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        if cache is not None:
            k, v = cache.add(k, v)
        group = self.heads // self.kv_heads
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o_proj(out.transpose(1, 2).reshape(b, t, -1))
```

Полносвязная сеть построена по схеме SwiGLU, без смещений, а в блоке две остаточные связи и нормализация перед каждой частью. Модели Qwen3-0.6B, 1.7B и 4B последним шагом умножают вектор на саму матрицу эмбеддингов, потому что вход и выход у них связаны. Начиная с 8B выходная матрица отдельная, и наш класс умеет и так и этак.

```python
class FeedForward(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, hidden = config["hidden_size"], config["intermediate_size"]
        self.gate_proj = nn.Linear(d, hidden, bias=False)
        self.up_proj = nn.Linear(d, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.self_attn = Attention(config)
        d, eps = config["hidden_size"], config["rms_norm_eps"]
        self.post_attention_layernorm = RMSNorm(d, eps)
        self.mlp = FeedForward(config)

    def forward(self, x, cos, sin, mask, cache=None):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask, cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class Qwen3(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config["vocab_size"], config["hidden_size"])
        n_layers = config["num_hidden_layers"]
        self.layers = nn.ModuleList([Block(config) for _ in range(n_layers)])
        self.norm = RMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.tied = config.get("tie_word_embeddings", False)
        if not self.tied:  # Qwen3-8B and larger have an output matrix of their own
            d, vocab = config["hidden_size"], config["vocab_size"]
            self.lm_head = nn.Linear(d, vocab, bias=False)

    def hidden(self, ids, positions, mask, caches=None):
        x = self.embed_tokens(ids)
        c = self.config
        cos, sin = rope_tables(positions, c["head_dim"], c["rope_theta"])
        for i, layer in enumerate(self.layers):
            # one mask for all layers, or a list with one per layer (section 7)
            layer_mask = mask[i] if isinstance(mask, list) else mask
            cache = caches[i] if caches is not None else None
            x = layer(x, cos, sin, layer_mask, cache)
        return self.norm(x)

    def logits(self, h):
        if self.tied:
            return h @ self.embed_tokens.weight.T  # the output layer is the embeddings
        return self.lm_head(h)

    def forward(self, ids, positions, mask, caches=None):
        return self.logits(self.hidden(ids, positions, mask, caches))
```

## 6. Официальные веса в нашем коде
{: id="6-the-official-weights-in-our-code"}

Модули мы назвали так же, как названы тензоры в чекпойнте Qwen, поэтому для пересадки достаточно отбросить приставку `model.`. Если вход и выход у модели связаны, в чекпойнте лежит ещё `lm_head.weight`, точная копия матрицы эмбеддингов. Модели она ни к чему, и мы её пропускаем. Во всём остальном `load_state_dict` придирчив: не хватит одного тензора или найдётся лишний, и он откажется работать.

```python
def load_qwen3(repo, dtype):
    config = text_config(repo)
    files = ["model.safetensors"]
    try:
        with open(hf_hub_download(repo, "model.safetensors.index.json")) as f:
            files = sorted(set(json.load(f)["weight_map"].values()))
    except Exception:
        pass  # a small model comes in one file
    state = {}
    for name in files:
        state.update(load_file(hf_hub_download(repo, name)))
    renamed = {}
    for key, value in state.items():
        if key == "lm_head.weight" and config.get("tie_word_embeddings", False):
            continue  # a copy of the embeddings
        renamed[key.removeprefix("model.")] = value.to(dtype)
    with torch.device("meta"):  # no memory for the random weights we are about to replace
        model = Qwen3(config)
    model.load_state_dict(renamed, strict=True, assign=True)
    return model.to(device).eval()


model = load_qwen3(REPO, torch.float32)
tok = AutoTokenizer.from_pretrained(REPO)
state = load_file(hf_hub_download(REPO, "model.safetensors"))
same = torch.equal(state["lm_head.weight"], state["model.embed_tokens.weight"])
print("lm_head equals the embeddings:", same)
del state
```

<pre class="tfs-printed" markdown="0"><code>lm_head equals the embeddings: True</code></pre>

Где же живут 596 млн параметров? Кто привык к большим моделям, не угадает.

```python
parts = {"embeddings (tied)": 0, "attention": 0, "QK-norm": 0, "feed-forward": 0,
         "other norms": 0}
for name, p in model.named_parameters():
    if name.startswith("embed_tokens"):
        parts["embeddings (tied)"] += p.numel()
    elif "q_norm" in name or "k_norm" in name:
        parts["QK-norm"] += p.numel()
    elif "self_attn" in name:
        parts["attention"] += p.numel()
    elif "mlp" in name:
        parts["feed-forward"] += p.numel()
    else:
        parts["other norms"] += p.numel()
total = sum(parts.values())
table(pd.DataFrame({"part": list(parts), "parameters": list(parts.values()),
                    "share": [f"{n / total:.1%}" for n in parts.values()]}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">part</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">parameters</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">share</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">embeddings (tied)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">155,582,464</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">26.1%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">attention</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">176,160,768</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">29.6%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">QK-norm</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7,168</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.0%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">feed-forward</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">264,241,152</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">44.3%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">other norms</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58,368</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.0%</td></tr></tbody></table></div>

Около четверти модели занимает таблица эмбеддингов: 151 936 строк по 1024 числа, по строке на токен. Служит она дважды, на входе и, раз эмбеддинги связаны, на выходе.

Доля внимания больше, чем у старых моделей, потому что все его головы вместе шире самой модели. А QK-norm добавляет несколько тысяч параметров, сущие гроши за ту пользу, которую мы видели в разделе 4.

Проверка та же, что в каждом уроке. Пропустим одни и те же токены через нашу модель и через модель Hugging Face, в 32-битных числах.

```python
reference = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.float32)
reference = reference.to(device).eval()
text = ("The Rhine rises in the Swiss Alps, flows through Lake Constance and along "
        "the French–German border, and reaches the North Sea through a delta in the "
        "Netherlands.")
ids = tok(text, return_tensors="pt").input_ids.to(device)
t = ids.shape[1]
positions = torch.arange(t, device=device)[None]
causal = torch.ones(t, t, dtype=torch.bool, device=device).tril()
with torch.no_grad():
    ours = model(ids, positions, causal)
    theirs = reference(ids).logits
print("tokens:", t)
print("largest logit:", f"{theirs.abs().max().item():.2f}")
print("max difference:", f"{(ours - theirs).abs().max().item():.2e}")
del reference
```

<pre class="tfs-printed" markdown="0"><code>tokens: 34
largest logit: 24.74
max difference: 6.96e-05</code></pre>

Наша модель расходится с моделью Hugging Face лишь на погрешность 32-битной арифметики, так что пересадка вышла точной. Кроме классов, написанных выше, в Qwen3 ничего нет.

Текст будет писать цикл из урока 4, которому теперь по плечу батч промптов разной длины. Промпты дополняют слева токенами-заполнителями (padding), чтобы последние токены всех строк стояли в одном столбце. От внимания заполнители скрыты, а позиции отсчитываются от первого настоящего токена строки.

Каждому токену разрешено видеть самого себя. Иначе заполнителю, перед которым стоят одни заполнители, смотреть было бы не на что, и вся его строка внимания превратилась бы в NaN.

```python
@torch.no_grad()
def generate(model, prompts, max_new_tokens, stop_id, prefix=None):
    b = len(prompts)
    width = max(len(p) for p in prompts)
    ids = torch.full((b, width), stop_id, device=device)
    real = torch.zeros(b, width, dtype=torch.bool, device=device)
    for i, p in enumerate(prompts):
        ids[i, width - len(p):] = torch.tensor(p, device=device)
        real[i, width - len(p):] = True
    caches = [Cache() for _ in model.layers]
    start = 0
    if prefix is not None:  # section 8: keys and values of a shared start, computed once
        for cache, (k, v) in zip(caches, prefix["kv"]):
            cache.k, cache.v = k.expand(b, -1, -1, -1), v.expand(b, -1, -1, -1)
        start = prefix["length"]
        shared = torch.ones(b, start, dtype=torch.bool, device=device)
        real = torch.cat([shared, real], dim=1)
    positions = (real.long().cumsum(dim=1) - 1).clamp(min=0)[:, start:]
    causal = torch.ones(width, start + width, dtype=torch.bool, device=device)
    causal = causal.tril(diagonal=start)
    itself = torch.zeros(width, start + width, dtype=torch.bool, device=device)
    itself[torch.arange(width), start + torch.arange(width)] = True
    mask = (causal & real[:, None, None, :]) | itself
    h = model.hidden(ids, positions, mask, caches)
    next_ids = model.logits(h[:, -1]).argmax(dim=-1)
    written = [next_ids]
    done = next_ids == stop_id
    position = positions[:, -1]
    for _ in range(max_new_tokens - 1):
        if bool(done.all()):
            break
        position = position + 1
        real = torch.cat([real, torch.ones(b, 1, dtype=torch.bool, device=device)], dim=1)
        mask = real[:, None, None, :]
        h = model.hidden(next_ids[:, None], position[:, None], mask, caches)
        next_ids = model.logits(h[:, -1]).argmax(dim=-1)
        next_ids = torch.where(done, torch.full_like(next_ids, stop_id), next_ids)
        written.append(next_ids)
        done = done | (next_ids == stop_id)
    rows = []
    for row in torch.stack(written, dim=1).tolist():
        rows.append(row[:row.index(stop_id)] if stop_id in row else row)
    return rows
```

Qwen3 одна, а режимов у неё два. В режиме размышлений (thinking) она сначала записывает ход мысли между `<think>` и `</think>`, а потом отвечает. В обычном режиме шаблон чата подсовывает ей пустую пару `<think></think>`, и модель отвечает сразу. Шаблон хранится в токенизаторе, поэтому весь переключатель уместился в один аргумент:

```python
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
question = ("Lena is three years older than Max. In five years their ages will add up "
            "to 41. How old is Max now?")
messages = [{"role": "user", "content": question}]
for thinking in [False, True]:
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=thinking)
    written = generate(model, [tok(prompt).input_ids], 2000 if thinking else 400, IM_END)[0]
    answer = tok.decode(written)
    print(f"--- thinking {'on' if thinking else 'off'}, {len(written)} tokens")
    print(answer if len(answer) < 1500 else answer[:700] + "\n[…]\n" + answer[-500:])
```

<pre class="tfs-printed" markdown="0"><code>--- thinking off, 211 tokens
We are given:

- Lena is **three years older** than Max.
- In **five years**, their **ages will add up to 41**.

Let’s define:

- Let Max’s current age be $ x $.
- Then Lena’s current age is $ x + 3 $.

In **five years**, their ages will be:

- Max: $ x + 5 $
- Lena: $ x + 3 + 5 = x + 8 $

So, their ages in five years add up to:

$$
(x + 5) + (x + 8) = 2x + 13
$$

We are told this sum is 41:

$$
2x + 13 = 41
$$

Subtract 13 from both sides:

$$
2x = 28
$$

Divide by 2:

$$
x = 14
$$

### ✅ Final Answer:
Max is **14 years old now**.
--- thinking on, 1576 tokens
&lt;think&gt;
Okay, let&#x27;s see. Lena is three years older than Max. So if I let Max&#x27;s current age be something, then Lena&#x27;s age would be Max&#x27;s age plus three. Let me write that down.

Let me assign variables. Let M represent Max&#x27;s current age. Then Lena&#x27;s age would be M + 3. 

Now, the problem says that in five years, their ages will add up to 41. So I need to figure out their ages in five years and then set up an equation. 

In five years, Max&#x27;s age will be M + 5, and Lena&#x27;s age will be (M + 3) + 5. Let me calculate that. 

So adding those together: (M + 5) + (M + 3 + 5) = 41. Wait, maybe I should just add them directly. 

Alternatively, maybe I can write it as (M + 5) + (M + 3 + 5) = 41. Let me c
[…]
herefore, we can set up the equation:

$$
(M + 5) + (M + 8) = 41
$$

Simplifying:

$$
2M + 13 = 41
$$

Subtract 13 from both sides:

$$
2M = 28
$$

Divide by 2:

$$
M = 14
$$

---

**Verification:**

- Max&#x27;s current age: $ 14 $
- Lena&#x27;s current age: $ 14 + 3 = 17 $
- In five years: Max will be $ 14 + 5 = 19 $, and Lena will be $ 17 + 5 = 22 $
- Sum of their ages in five years: $ 19 + 22 = 41 $, which matches the problem statement.

---

**Final Answer:**

Max is currently $\boxed{14}$ years old.</code></pre>

Оба ответа верны, Максу четырнадцать лет. Без размышлений модель сразу пишет аккуратное решение. С размышлениями она сначала долго разговаривает сама с собой: составляет уравнение, сомневается, составляет его снова, проверяет результат. И, потратив в несколько раз больше токенов, пишет тот же ответ.

На такой лёгкой задаче раздумья ничего не дают. Окупаются они там, где первая попытка заводит не туда, но платить за них токенами приходится в любом случае.

## 7. Скользящее окно и локальные слои
{: id="7-sliding-window-attention-and-local-layers"}

Группы запросов уменьшают кэш в расчёте на токен, а скользящее окно ограничивает число самих токенов. В *локальном* слое каждый токен смотрит только на последние $$W$$ токенов, считая и себя:

$$\text{токен } i \text{ видит токен } j \quad \Longleftrightarrow \quad i - W < j \le i.$$

В сентябре 2023 года Mistral 7B получила в каждом слое окно в 4096 токенов, и авторы сразу оговорились, что окно ещё не горизонт. Второй слой читает выходы первого, а каждый из них уже подытожил целое окно, поэтому с каждым слоем модель заглядывает назад ещё примерно на $$W$$ токенов (с нашей маской на $$W - 1$$, а в статье о Mistral позиция видит $$W$$ предыдущих токенов). По подсчётам авторов, в последнем слое при W=4096 внимание теоретически охватывает примерно 131 тыс. токенов<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Jiang, A. Q., Sablayrolles, A., Mensch, A., et al. (2023). Mistral 7B. arXiv:2310.06825.">8</a>]</sup>. Кэш же никогда не хранит больше $$W$$ токенов. *Кольцевой буфер* (rolling buffer) записывает токен $$i$$ в ячейку $$i \bmod W$$ поверх токена, который только что вышел из окна, и на последовательности в 32 тыс. токенов это «сокращает расход памяти на кэш в 8 раз, не ухудшая качества модели».

<img class="tfs-figure tfs-light" src="/assets/posts/arch/06/ru/window-light.png" width="760" alt="Маска, дальность и кэш при окне в четыре токена. Вверху слева каузальная маска глобального внимания, закрашенный нижний треугольник, и маска локального слоя, полоса вдоль диагонали. Вверху справа видно, докуда дотягивается токен 11: через один локальный слой он собирает сведения с четырёх токенов, через два с семи, через три с десяти, считая его самого, потому что каждый слой читает то, что подытожил предыдущий. Внизу кольцевой буфер из четырёх ячеек, где токен i ложится в ячейку i mod 4 поверх токена, вышедшего из окна" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/06/ru/window-dark.png" width="760" alt="Маска, дальность и кэш при окне в четыре токена. Вверху слева каузальная маска глобального внимания, закрашенный нижний треугольник, и маска локального слоя, полоса вдоль диагонали. Вверху справа видно, докуда дотягивается токен 11: через один локальный слой он собирает сведения с четырёх токенов, через два с семи, через три с десяти, считая его самого, потому что каждый слой читает то, что подытожил предыдущий. Внизу кольцевой буфер из четырёх ячеек, где токен i ложится в ячейку i mod 4 поверх токена, вышедшего из окна" loading="lazy">

Кольцевой буфер — это несколько строк поверх нашего `Cache`. Он хранит не больше $$W$$ ключей и значений и даже порядка в них не соблюдает: позиция токена уже вошла в его ключ вместе с поворотом, а где в памяти этот ключ лежит, вниманию безразлично.

```python
class RollingCache:
    def __init__(self, window):
        self.window = window
        self.k = None
        self.v = None
        self.seen = 0  # tokens written so far

    def add(self, k, v):
        for i in range(k.shape[2]):  # one token at a time, as during generation
            slot = self.seen % self.window
            if self.k is None:
                self.k = k[:, :, i:i + 1]
                self.v = v[:, :, i:i + 1]
            elif self.k.shape[2] < self.window:
                self.k = torch.cat([self.k, k[:, :, i:i + 1]], dim=2)
                self.v = torch.cat([self.v, v[:, :, i:i + 1]], dim=2)
            else:
                self.k[:, :, slot] = k[:, :, i]
                self.v[:, :, slot] = v[:, :, i]
            self.seen += 1
        return self.k, self.v
```

Если два способа считают одно и то же, ответы обязаны совпасть. Пусть Qwen3 дважды прочтёт текст с окном 16 в каждом слое: сначала весь сразу, с маской в виде полосы, потом токен за токеном, с кольцевым буфером на 16 ячеек и вовсе без маски. Qwen3 с окном не обучали, но арифметика об этом не знает.

```python
W = 16
t = ids.shape[1]
i = torch.arange(t, device=device)
band = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < W)
with torch.no_grad():
    banded = model(ids, positions, band)
    caches = [RollingCache(W) for _ in model.layers]
    stepwise = []
    for step in range(t):
        keys = min(step + 1, W)
        everything = torch.ones(1, 1, 1, keys, dtype=torch.bool, device=device)
        token, where = ids[:, step:step + 1], positions[:, step:step + 1]
        stepwise.append(model(token, where, everything, caches))
    stepwise = torch.cat(stepwise, dim=1)
print("tokens:", t, "window:", W, "slots in each cache:", caches[0].k.shape[2])
print("max difference:", f"{(banded - stepwise).abs().max().item():.2e}")
```

<pre class="tfs-printed" markdown="0"><code>tokens: 34 window: 16 slots in each cache: 16
max difference: 1.01e-04</code></pre>

Ответы совпали с точностью до округления, а больше 16 ячеек буферу так и не понадобилось. Кольцевой кэш просто по-своему хранит то, что маска-полоса разрешает видеть каждому токену.

Моду на локальное внимание вернула Gemma 2, где локальные и глобальные слои чередовались один к одному.

В Gemma 3 на каждый глобальный слой пришлось уже пять локальных с окном в 1024 токена (а у модели 1B, судя по конфигурации, в 512), в Ministral 8B по три локальных с окном в 32 768, а gpt-oss снова чередует слои через один, с окном всего в 128 токенов.

Глобальные слои разносят сведения по всему контексту. Локальные, а их половина или больше, занимают одинаково много памяти, как бы ни вырос контекст. Вот слой за слоем все модели из раздела 1, у которых есть локальные:

```python
mixed = [name for name in names if "local" in layer_kinds(configs[name])]
longest = max(configs[n]["num_hidden_layers"] for n in mixed)
fig, ax = plt.subplots(figsize=(9.6, 0.42 * len(mixed) + 1.0))
for row, name in enumerate(mixed):
    for layer, kind in enumerate(layer_kinds(configs[name])):
        color = COLORS["att"] if kind == "global" else COLORS["att_tint"]
        cell = plt.Rectangle((layer, row - 0.36), 0.86, 0.72, color=color, linewidth=0)
        ax.add_patch(cell)
    window = configs[name]["sliding_window"]
    ax.text(longest + 0.8, row, f"window {window:,}", va="center",
            color=COLORS["muted"], fontsize=9)
ax.set_xlim(-0.5, longest + 9)
ax.set_ylim(len(mixed) - 0.4, -0.6)
ax.set_yticks(range(len(mixed)), mixed)
ax.set_xlabel("layer (dark: global attention, light: local)")
ax.set_title("Where the global layers are")
ax.grid(False)
ax.spines["left"].set_visible(False)
ax.spines["bottom"].set_visible(False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/06/ru/output-04.png" alt="Где стоят глобальные слои у пяти моделей с локальным вниманием. Тёмным отмечены глобальные слои, светлым локальные, справа подписан размер окна. У Mistral 7B глобальных слоёв нет, у Gemma 2 9B и gpt-oss 20B они идут через один, у обеих Gemma 3 глобален каждый шестой" loading="lazy">

Много ли теряет модель, когда большинство её слоёв перестаёт видеть вдаль? Если её так и обучали, то почти ничего, отвечают авторы Gemma. По их наблюдениям, соотношение локальных и глобальных слоёв едва сказывается на перплексии, да и само окно «можно значительно уменьшить без ущерба для перплексии».

Мы же спросим о модели, которую обучали безо всякого окна. Что станет с Qwen3, если окно ей навязать?

Возьмём дюжину статей Википедии длиной не меньше 4096 токенов и на каждой позиции измерим, с какой потерей модель предсказывает токен, а потом усредним по статьям. Масок будет пять: глобальное внимание повсюду, как при обучении; окно в 512 токенов в каждом слое; порядок Gemma 3, где за пятью локальными слоями с окном 512 идёт один глобальный; и ещё раз две последние, но с условием, что первые четыре токена текста видны каждому слою. Зачем нужно это условие, станет ясно из результатов.

```python
articles, current = [], []
for line in pd.read_parquet(path)["text"].tolist():
    # a new top-level heading, " = Title = ", starts an article
    if re.match(r"^ = [^=].* = \n$", line) and current:
        articles.append("".join(current))
        current = []
    current.append(line)
articles.append("".join(current))
LENGTH = 1024 if SMOKE else 4096
long_texts = []
for article in articles:
    article_ids = tok(article).input_ids
    if len(article_ids) >= LENGTH:
        long_texts.append(article_ids[:LENGTH])
long_texts = long_texts[:2 if SMOKE else 12]
print(len(long_texts), "articles of", LENGTH, "tokens")
```

<pre class="tfs-printed" markdown="0"><code>12 articles of 4096 tokens</code></pre>

```python
n_layers = config["num_hidden_layers"]
i = torch.arange(LENGTH, device=device)
causal = i[None, :] <= i[:, None]


def window_mask(window, sink=0):
    mask = causal & (i[:, None] - i[None, :] < window)
    if sink:
        mask = mask | (causal & (i[None, :] < sink))  # the first `sink` tokens stay visible
    return mask


def local_global(window, sink=0):
    local = window_mask(window, sink)
    return [causal if (k + 1) % 6 == 0 else local for k in range(n_layers)]


SETUPS = {
    "global everywhere (as trained)": [causal] * n_layers,
    "window of 512 everywhere": [window_mask(512)] * n_layers,
    "5 local : 1 global": local_global(512),
    "window of 512 + first 4 tokens": [window_mask(512, sink=4)] * n_layers,
    "5 local : 1 global + first 4 tokens": local_global(512, sink=4),
}
by_position = {}
for name, masks in SETUPS.items():
    total = torch.zeros(LENGTH - 1, device=device)
    for article_ids in long_texts:
        x = torch.tensor([article_ids], device=device)
        with torch.no_grad():
            h = model.hidden(x, i[None], masks)
            logits = model.logits(h[0, :-1]).float()
        total += F.cross_entropy(logits, x[0, 1:], reduction="none")
    by_position[name] = (total / len(long_texts)).cpu().numpy()

edges = [e for e in [0, 512, 1024, 2048] if e < LENGTH - 1] + [LENGTH - 1]
summary = []
for name, losses in by_position.items():
    row = {"attention": name}
    for lo, hi in zip(edges[:-1], edges[1:]):
        row[f"tokens {lo}–{hi}"] = losses[lo:hi].mean()
    summary.append(row)
table(pd.DataFrame(summary), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">attention</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens 0–512</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens 512–1024</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens 1024–2048</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">tokens 2048–4095</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">global everywhere (as trained)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.066</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.981</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.935</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.812</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">window of 512 everywhere</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.066</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.366</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.085</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.009</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5 local : 1 global</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.066</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.604</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.734</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5.543</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">window of 512 + first 4 tokens</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.066</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.058</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.137</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.042</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5 local : 1 global + first 4 tokens</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.066</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.057</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.127</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.030</td></tr></tbody></table></div>

```python
fig, ax = plt.subplots(figsize=(8, 3.8))
colors = [COLORS["ink"], COLORS["dec"], COLORS["data"], COLORS["att"], COLORS["enc"]]
for (name, losses), color in zip(by_position.items(), colors):
    smooth = np.convolve(losses, np.ones(64) / 64, mode="valid")
    ax.plot(np.arange(len(smooth)) + 32, smooth, color=color, label=name, linewidth=1.4)
ax.axvline(512, color=COLORS["line"], linestyle="--")
ax.text(530, 0.5, "the window ends", color=COLORS["muted"], fontsize=9, va="center",
        transform=ax.get_xaxis_transform())
ax.set_xlabel("position of the predicted token")
ax.set_ylabel("loss, averaged over 64 positions")
ax.set_title("Qwen3-0.6B with windows it was never trained with")
ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.2),
          ncol=2)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/06/ru/output-05.png" alt="Окно, к которому Qwen3-0.6B не приучали, губит её, если не оставить на виду первые четыре токена. Слева направо растёт позиция предсказываемого токена, снизу вверх потеря. Сразу за 512-м токеном, где кончается окно, потеря у двух масок с окном взлетает с трёх выше пяти. У тех же масок, которым оставили первые четыре токена, она держится около трёх, чуть выше глобального внимания" loading="lazy">

До 512-го токена все маски совпадают с глобальным вниманием, и потеря у них одна. Дальше окно в 512 токенов в каждом слое оборачивается бедствием: потеря подскакивает больше чем вдвое и вниз уже не возвращается.

Один глобальный слой из шести спасает совсем немного. Неожиданность ждёт в двух последних строках таблицы. Оставьте первые четыре токена текста на виду у каждого слоя, и модель с окном держится рядом с глобальной до самого 4096-го токена.

Что в этих токенах написано, неважно. Сяо с соавторами обнаружили, что языковые модели отдают изрядную долю внимания первым токенам текста, какими бы те ни были. Softmax обязан кому-нибудь раздать весь свой вес, а первые токены видны всем последующим, вот на них внимание и паркуется.

Авторы назвали их *стоками внимания* (attention sinks) и показали: «если сохранить KV начальных токенов, качество внимания с окном по большей части восстановится»<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Источник 9: Xiao, G., Tian, Y., Chen, B., Han, S., &amp; Lewis, M. (2023). Efficient streaming language models with attention sinks. ICLR 2024.">9</a>]</sup>. Отрежьте стоки окном, и головам, которые ими пользовались, станет некуда девать внимание.

Разрыв, который всё-таки остаётся между строками со стоками и глобальным вниманием, и есть настоящая цена близорукости. С позицией он растёт, потому что глобальному вниманию достаётся всё больше контекста.

Модели, которые с самого начала обучали с окнами, привыкают с ними жить. А у gpt-oss сток встроен прямо в каждую голову: «у каждой головы внимания есть выученное смещение в знаменателе softmax»<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Источник 10: OpenAI (2025). gpt-oss-120b &amp; gpt-oss-20b model card. arXiv:2508.10925.">10</a>]</sup>.

## 8. LoRA учит маленькую модель ремеслу
{: id="8-teaching-the-small-model-a-job-with-lora"}

Роман за вас модель на 0,6 млрд параметров не напишет, зато одну узкую работу сделает быстро и дёшево, хоть на домашнем компьютере, хоть на телефоне. Работу возьмём ту, которой занят любой голосовой помощник: превратить произнесённую команду в структурированный запрос. Из «Wake me up at five am this week» («разбуди меня в пять утра на этой неделе») должно получиться вот что:

```json
{"intent": "alarm_set", "slots": [["time", "five am"], ["date", "this week"]]}
```

Намерение (intent) выбирается из готового списка, а значение каждого слота (slot), то есть поля с подробностями, списывается из команды слово в слово, чтобы приложение с будильником знало, что делать.

Данные возьмём из набора MASSIVE, который Amazon выпустила в 2022 году. Это 1 млн правдоподобных команд для виртуального помощника на 51 языке, причём на всех языках команды одни и те же, и каждая размечена. Всего в разметке 18 областей, 60 намерений и 55 слотов<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Источник 11: FitzGerald, J., Hench, C., Peris, C., et al. (2022). MASSIVE: a 1M-example multilingual natural language understanding dataset with 51 typologically-diverse languages. ACL 2023. Data: github.com/alexa/massive, CC BY 4.0.">11</a>]</sup>.

Английские команды пришли из более раннего набора, SLURP, а профессиональные переводчики пошли дальше перевода и *локализовали* их, то есть перенесли на местную почву. По-английски человек спрашивает о культурных событиях в Калифорнии, а по-русски уже о событиях в Ленинградской области, и слоты в переводе тоже размечены. Лицензия у набора CC BY 4.0, официальный архив весит 40 МБ.

```python
DATA = WORK_DIR / "massive"
if not (DATA / "1.1").exists():
    DATA.mkdir(parents=True, exist_ok=True)
    url = ("https://amazon-massive-nlu-dataset.s3.amazonaws.com/"
           "amazon-massive-dataset-1.1.tar.gz")
    urllib.request.urlretrieve(url, DATA / "massive.tar.gz")
    with tarfile.open(DATA / "massive.tar.gz") as archive:
        archive.extractall(DATA)


def read_locale(locale):
    rows = []
    for line in open(DATA / "1.1" / "data" / f"{locale}.jsonl", encoding="utf-8"):
        row = json.loads(line)
        # slots are marked inside the command: "wake me up at [time : five am]"
        row["slots"] = [[kind, value.strip()] for kind, value
                        in re.findall(r"\[(\w+) : ([^\]]+)\]", row["annot_utt"])]
        rows.append(row)
    return rows


english, russian = read_locale("en-US"), read_locale("ru-RU")
russian_by_id = {row["id"]: row for row in russian}
for part in ["train", "dev", "test"]:
    count = sum(row["partition"] == part for row in english)
    print(part, count, "commands in each language")
intents = sorted({row["intent"] for row in english if row["partition"] == "train"})
slot_types = sorted({kind for row in english if row["partition"] == "train"
                     for kind, _ in row["slots"]})
print(len(intents), "intents,", len(slot_types), "slot types")
```

<pre class="tfs-printed" markdown="0"><code>train 11514 commands in each language
dev 2033 commands in each language
test 2974 commands in each language
60 intents, 55 slot types</code></pre>

```python
def target(row):
    return json.dumps({"intent": row["intent"], "slots": row["slots"]}, ensure_ascii=False)


random.seed(SEED)
candidates = [row for row in english
              if row["partition"] == "test" and len(row["slots"]) >= 2]
shown = random.sample(candidates, 4)
table(pd.DataFrame({"English": [row["utt"] for row in shown],
                    "Russian": [russian_by_id[row["id"]]["utt"] for row in shown],
                    "English JSON": [target(row) for row in shown],
                    "Russian JSON": [target(russian_by_id[row["id"]]) for row in shown]}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Russian</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English JSON</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Russian JSON</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">convert current time from g. m. t. to e. s. t.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">конвертировть текущее время со среднего времени по гринвичу в североамериканское восточное время</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;datetime_convert&quot;, &quot;slots&quot;: [[&quot;time_zone&quot;, &quot;g. m. t.&quot;], [&quot;time_zone&quot;, &quot;e. s. t.&quot;]]}</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;datetime_convert&quot;, &quot;slots&quot;: [[&quot;time_zone&quot;, &quot;среднего времени по гринвичу&quot;], [&quot;time_zone&quot;, &quot;североамериканское восточное время&quot;]]}</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">play lady by kenny roger</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">включи покинула чат клавы коки</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;play_music&quot;, &quot;slots&quot;: [[&quot;song_name&quot;, &quot;lady&quot;], [&quot;artist_name&quot;, &quot;kenny roger&quot;]]}</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;play_music&quot;, &quot;slots&quot;: [[&quot;song_name&quot;, &quot;покинула чат&quot;], [&quot;artist_name&quot;, &quot;клавы коки&quot;]]}</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">add a lunch with mike</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">добавь обед с михаилом</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;calendar_set&quot;, &quot;slots&quot;: [[&quot;meal_type&quot;, &quot;lunch&quot;], [&quot;person&quot;, &quot;mike&quot;]]}</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;calendar_set&quot;, &quot;slots&quot;: [[&quot;meal_type&quot;, &quot;обед&quot;], [&quot;person&quot;, &quot;михаилом&quot;]]}</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">block one hour from ten tomorrow morning</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">выдели один час с десяти завтрашним утром</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;calendar_set&quot;, &quot;slots&quot;: [[&quot;time&quot;, &quot;one hour&quot;], [&quot;time&quot;, &quot;ten&quot;], [&quot;date&quot;, &quot;tomorrow&quot;], [&quot;timeofday&quot;, &quot;morning&quot;]]}</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;calendar_set&quot;, &quot;slots&quot;: [[&quot;time&quot;, &quot;один час&quot;], [&quot;time&quot;, &quot;десяти&quot;], [&quot;date&quot;, &quot;завтрашним&quot;], [&quot;timeofday&quot;, &quot;утром&quot;]]}</td></tr></tbody></table></div>

Местная почва видна и в этих строках. Песня Кенни Роджерса превратилась в песню Клавы Коки, и имя певицы попало в слот в родительном падеже, как того требует фраза: *клавы коки*. Майк стал Михаилом, да ещё в творительном: *михаилом*.

Значит, русское значение слота не обязано стоять в словарной форме, и списывать его модель должна в том виде, в каком встретила в команде. Писали команды люди, и опечатки у них человеческие: в слове *конвертировть* потерялась буква.

Качество, как и в статье о MASSIVE, измеряют тремя числами. Первое — доля команд, в которых верно угадано намерение. Второе, F1 по слотам, засчитывает слот, только если совпали и его вид, и значение. Третье, самое важное для будильника, показывает, в какой доле команд совпало всё. Ответ, который не разбирается как JSON, не получает ничего.

```python
def parse(text):
    try:
        answer = json.loads(text.strip())
    except json.JSONDecodeError:
        return None
    if not isinstance(answer, dict) or not isinstance(answer.get("intent"), str):
        return None
    slots = []
    for slot in answer.get("slots", []) if isinstance(answer.get("slots"), list) else []:
        is_pair = isinstance(slot, list) and len(slot) == 2
        if is_pair and all(isinstance(s, str) for s in slot):
            slots.append((slot[0], slot[1].strip().lower()))
    return {"intent": answer["intent"], "slots": slots}


def score(rows, outputs):
    valid = intent = exact = 0
    found = wrong = missed = 0
    for row, output in zip(rows, outputs):
        gold = sorted((kind, value.lower()) for kind, value in row["slots"])
        answer = parse(output)
        if answer is None:
            missed += len(gold)
            continue
        valid += 1
        predicted = sorted(answer["slots"])
        intent += answer["intent"] == row["intent"]
        exact += answer["intent"] == row["intent"] and predicted == gold
        remaining = list(gold)
        for slot in predicted:
            if slot in remaining:
                found += 1
                remaining.remove(slot)
            else:
                wrong += 1
        missed += len(remaining)
    precision = found / max(found + wrong, 1)
    recall = found / max(found + missed, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    n = len(rows)
    return {"valid JSON": valid / n, "intent": intent / n, "slot F1": f1,
            "exact": exact / n}


print(score(shown, [target(row) for row in shown]))
print(score(shown, ['{"intent": "alarm_set", "slots": []}'] * 4))
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;valid JSON&#x27;: 1.0, &#x27;intent&#x27;: 1.0, &#x27;slot F1&#x27;: 1.0, &#x27;exact&#x27;: 1.0}
{&#x27;valid JSON&#x27;: 1.0, &#x27;intent&#x27;: 0.0, &#x27;slot F1&#x27;: 0.0, &#x27;exact&#x27;: 0.0}</code></pre>

**Точка отсчёта: просим вежливо.** Чат-модели можно объяснить задачу безо всякого обучения, прямо в системном промпте: описать формат, перечислить 60 намерений и 55 видов слотов, привести три примера. Такой промпт занимает несколько сотен токенов (сколько именно, увидим чуть ниже), и он один и тот же для каждой команды.

Пересчитывать его ключи и значения на каждый запрос было бы расточительно. Посчитаем их однажды, а каждый батч будем начинать с копии. Приём называется *кэшированием префикса* (prefix caching), и серверы для LLM вроде vLLM применяют его сами, блоками токенов, всякий раз, когда у промптов общее начало. Наша функция `generate` уже умеет принимать префикс, осталось его изготовить:

```python
def schema_prompt(train_rows):
    examples = random.Random(0).sample([row for row in train_rows if row["slots"]], 3)
    lines = ["You turn commands for a voice assistant into JSON.",
             "Answer with one JSON object only: "
             '{"intent": INTENT, "slots": [[SLOT_TYPE, VALUE], ...]}.',
             "INTENT is exactly one of: " + ", ".join(intents) + ".",
             "SLOT_TYPE is exactly one of: " + ", ".join(slot_types) + ".",
             "VALUE is copied word for word from the command, in the command's language. "
             "Use an empty list when there are no slots.",
             "Examples:"]
    for row in examples:
        lines.append(row["utt"] + " -> " + target(row))
    return "\n".join(lines)


def chat_parts(system):
    marker = "<<COMMAND>>"
    messages = [{"role": "user", "content": marker}]
    if system:
        messages = [{"role": "system", "content": system}] + messages
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    return text.split(marker)  # what comes before the command, and after it


@torch.no_grad()
def make_prefix(model, prefix_ids):
    caches = [Cache() for _ in model.layers]
    t = len(prefix_ids)
    x = torch.tensor([prefix_ids], device=device)
    causal = torch.ones(t, t, dtype=torch.bool, device=device).tril()
    model.hidden(x, torch.arange(t, device=device)[None], causal, caches)
    return {"kv": [(cache.k, cache.v) for cache in caches], "length": t}


def run(model, rows, system=None, batch=64):
    before, after = chat_parts(system)
    prefix = make_prefix(model, tok(before, add_special_tokens=False).input_ids)
    prompts = [tok(row["utt"] + after, add_special_tokens=False).input_ids for row in rows]
    # similar lengths in a batch, so less padding
    order = sorted(range(len(rows)), key=lambda k: len(prompts[k]))
    outputs = [None] * len(rows)
    start = time.time()
    for s in range(0, len(order), batch):
        chosen = order[s:s + batch]
        answers = generate(model, [prompts[k] for k in chosen], 110, IM_END, prefix)
        for k, written in zip(chosen, answers):
            outputs[k] = tok.decode(written)
    return outputs, time.time() - start
```

Экзамен проведём на 500 тестовых командах, выбранных раз и навсегда, одних и тех же по-английски и по-русски. Сдавать его будут Qwen3-0.6B и Qwen3-4B, обе в 16-битных числах, иначе вторая не поместилась бы на T4. Наш класс загружает и её, без единой правки, потому что у плотных моделей семейства одна архитектура.

```python
train_en = [row for row in english if row["partition"] == "train"]
train_ru = [row for row in russian if row["partition"] == "train"]
test_en = [row for row in english if row["partition"] == "test"]
test_ru = [russian_by_id[row["id"]] for row in test_en]
if SMOKE:
    test_en, test_ru = test_en[:32], test_ru[:32]
sample = sorted(random.Random(7).sample(range(len(test_en)), min(500, len(test_en))))
sample_en = [test_en[k] for k in sample]
sample_ru = [test_ru[k] for k in sample]
system = schema_prompt(train_en)
print(len(tok(system).input_ids), "tokens in the system prompt")

scores = []
outputs = {}
model = model.to(HALF)
baselines = [(REPO, 64)] if SMOKE else [(REPO, 64), ("Qwen/Qwen3-4B", 16)]
for repo, batch in baselines:
    if repo != REPO:
        del model
        torch.cuda.empty_cache()
        model = load_qwen3(repo, HALF)
    name = repo.split("/")[1]
    for language, rows in [("English", sample_en), ("Russian", sample_ru)]:
        written, seconds = run(model, rows, system, batch)
        method = name.removeprefix("Qwen3-") + ", instructions"
        outputs[method, language] = written
        scores.append({"method": method, "language": language, "commands": len(rows),
                       **score(rows, written), "seconds": seconds})
table(pd.DataFrame(scores), digits=3)
```

<pre class="tfs-printed" markdown="0"><code>582 tokens in the system prompt</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">language</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">commands</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">valid JSON</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">intent</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">slot F1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">exact</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">seconds</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.6B, instructions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">English</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.990</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.460</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.170</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56.494</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.6B, instructions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Russian</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.924</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.346</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.030</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.010</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">73.703</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">4B, instructions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">English</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.998</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.694</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.344</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.184</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">148.817</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">4B, instructions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Russian</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.632</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.267</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">173.983</td></tr></tbody></table></div>

Одними инструкциями ни одну из двух моделей в голосового помощника не превратить. Корректный JSON обе пишут почти всегда, так что форма соблюдена, хромает содержание. Модель на 0,6 млрд параметров верно угадывает намерение меньше чем в половине команд, да и слоты редко заполняет правильно.

Модель на 4 млрд намерения угадывает гораздо лучше, но полностью верной у неё выходит меньше чем одна команда из пяти, а работает она в два с лишним раза дольше. По-русски обе модели отвечают хуже.

**LoRA.** Можно было бы дообучить все 596 млн параметров. Но AdamW держит по два числа на каждый параметр, сверх самого параметра и его градиента, да и заводить по целой модели на каждую задачу накладно. В 2021 году команда из Microsoft предположила, что у поправки, которую дообучение вносит в матрицу весов, низкий «внутренний ранг», и предложила учить одну эту поправку, записав её как произведение двух тонких матриц<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Источник 12: Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., &amp; Chen, W. (2021). LoRA: low-rank adaptation of large language models. ICLR 2022.">12</a>]</sup>. Замороженная матрица $$W \in \mathbb{R}^{d_{out} \times d_{in}}$$ превращается в

$$W' = W + \frac{\alpha}{r} B A,$$

$$A \in \mathbb{R}^{r \times d_{in}}, \qquad B \in \mathbb{R}^{d_{out} \times r},$$

где ранг $$r$$ равен 8 или 16, тогда как $$d_{in}$$ и $$d_{out}$$ исчисляются тысячами. Вначале $$B$$ состоит из одних нулей, поэтому модель стартует ровно с того места, где остановилась. Множитель $$\alpha / r$$ избавляет от необходимости заново подбирать скорость обучения при смене ранга.

Как сообщают авторы, на GPT-3 LoRA способна сократить число обучаемых параметров в 10 000 раз, а потребность в видеопамяти в 3 раза. А поскольку после обучения $$BA$$ можно прибавить к $$W$$, дообученная модель работает ровно с той же скоростью, что исходная.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/06/ru/lora-light.png" width="760" alt="LoRA прокладывает обход вокруг замороженной матрицы. Вход x идёт через замороженную матрицу W размера d_out на d_in и одновременно через две маленькие обучаемые: A сжимает его до r чисел, B разворачивает их обратно до d_out. Выходы складываются, причём низкоранговый путь умножен на α / r. Вначале B состоит из нулей, и модель ничем не отличается от исходной. После обучения произведение B и A прибавляют к W, и обход исчезает" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/06/ru/lora-dark.png" width="760" alt="LoRA прокладывает обход вокруг замороженной матрицы. Вход x идёт через замороженную матрицу W размера d_out на d_in и одновременно через две маленькие обучаемые: A сжимает его до r чисел, B разворачивает их обратно до d_out. Выходы складываются, причём низкоранговый путь умножен на α / r. Вначале B состоит из нулей, и модель ничем не отличается от исходной. После обучения произведение B и A прибавляют к W, и обход исчезает" loading="lazy">

```python
class LoRA(nn.Module):
    def __init__(self, base, rank=16, alpha=32):
        super().__init__()
        self.base = base  # the frozen linear layer
        where = base.weight.device
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=where))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))  # as PEFT; the paper: Gaussian
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=where))
        self.scale = alpha / rank

    def forward(self, x):
        low_rank = (x @ self.A.T.to(x.dtype)) @ self.B.T.to(x.dtype)
        return self.base(x) + low_rank * self.scale


TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def add_lora(model):
    for p in model.parameters():
        p.requires_grad = False
    for block in model.layers:
        for part in [block.self_attn, block.mlp]:
            for name in TARGETS:
                if hasattr(part, name):
                    setattr(part, name, LoRA(getattr(part, name)))
    return [p for p in model.parameters() if p.requires_grad]
```

Обучающий пример — это короткий чат безо всякого системного промпта. Пользователь присылает команду, помощник отвечает JSON, а в конце стоит `<|im_end|>`, чтобы модель научилась вовремя замолкать. Потеря считается только по токенам ответа.

Замороженная модель остаётся в 16-битных числах, а матрицы LoRA, их градиенты и состояние AdamW хранятся в 32-битных. Чтобы мелкие градиенты не обнулились на 16-битном обратном проходе, функцию потерь масштабируют. Учим за один проход по 11 514 английским командам, по 32 на шаг.

Сквозь модель эти 32 команды идут по восемь, а градиенты перед шагом складываются. Сам шаг от этого не меняется, зато длинным командам хватает памяти T4.

```python
def examples_of(rows):
    before, after = chat_parts(None)
    examples = []
    for row in rows:
        prompt = tok(before + row["utt"] + after, add_special_tokens=False).input_ids
        answer = tok(target(row), add_special_tokens=False).input_ids + [IM_END]
        examples.append((prompt, answer))
    return examples


def answer_loss(model, chunk):
    """The loss summed over the answers' tokens of a few examples, padded to one width."""
    n = len(chunk)
    width = max(len(p) + len(a) for p, a in chunk)
    ids = torch.full((n, width), IM_END, device=device)
    labels = torch.full((n, width), -100, device=device)
    real = torch.zeros(n, width, dtype=torch.bool, device=device)
    for k, (prompt, answer) in enumerate(chunk):
        sequence = prompt + answer
        ids[k, :len(sequence)] = torch.tensor(sequence, device=device)
        # the logits at position p predict the token at p + 1
        first, last = len(prompt) - 1, len(sequence) - 1
        labels[k, first:last] = torch.tensor(answer, device=device)
        real[k, :len(sequence)] = True
    positions = torch.arange(width, device=device)[None].expand(n, -1)
    causal = torch.ones(width, width, dtype=torch.bool, device=device).tril()
    itself = torch.eye(width, dtype=torch.bool, device=device)
    mask = (causal & real[:, None, None, :]) | itself
    h = model.hidden(ids, positions, mask)
    scored = labels != -100
    logits = model.logits(h[scored]).float()
    return F.cross_entropy(logits, labels[scored], reduction="sum")


def train_lora(model, rows, batch=4 if SMOKE else 32, micro=2 if SMOKE else 8,
               peak_lr=2e-4, warmup=30):
    params = add_lora(model)
    optimizer = torch.optim.AdamW(params, lr=peak_lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    examples = examples_of(rows)
    order = list(range(len(examples)))
    random.Random(1).shuffle(order)
    if SMOKE:
        order = order[:4 * batch]
    history = []
    model.train()
    for step, s in enumerate(range(0, len(order), batch)):
        chunk = [examples[k] for k in order[s:s + batch]]
        tokens = sum(len(answer) for _, answer in chunk)
        for group in optimizer.param_groups:
            group["lr"] = peak_lr * min(1.0, (step + 1) / warmup)
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for m in range(0, len(chunk), micro):  # the pieces' gradients add up
            loss = answer_loss(model, chunk[m:m + micro]) / tokens
            scaler.scale(loss).backward()
            total += loss.item()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(optimizer)
        scaler.update()
        history.append(total)
    model.eval()
    return params, history
```

```python
del model
torch.cuda.empty_cache()
model = load_qwen3(REPO, HALF)
start = time.time()
params, history = train_lora(model, train_en)
trained = sum(p.numel() for p in params)
frozen = sum(p.numel() for p in model.parameters()) - trained
print(f"{len(history)} steps in {time.time() - start:.0f} s")
print(f"trained {trained:,} parameters, {trained / frozen:.2%} of the frozen {frozen:,}")

fig, ax = plt.subplots(figsize=(6.4, 3.0))
ax.plot(history, color=COLORS["enc"], linewidth=1)
ax.set_yscale("log")
ax.set_xlabel("step (32 commands each)")
ax.set_ylabel("loss on the answer's tokens")
ax.set_title("LoRA on Qwen3-0.6B trained on English commands only")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>360 steps in 328 s
trained 10,092,544 parameters, 1.69% of the frozen 596,049,920</code></pre>

<img class="tfs-output" src="/assets/posts/arch/06/ru/output-06.png" alt="Главное адаптер схватывает за первые полсотни шагов. Потеря на токенах ответа падает с четырёх примерно до 0,2, а дальше колеблется около 0,1. Обучение идёт только на английских командах, по 32 на шаг, шкала логарифмическая" loading="lazy">

Ни одной русской команды адаптер не видел, и инструкций ему никто не давал. На вход идёт сама команда и больше ничего, как при обучении.

```python
def evaluate(model, method):
    for language, rows in [("English", test_en), ("Russian", test_ru)]:
        written, seconds = run(model, rows)
        outputs[method, language] = written
        scores.append({"method": method, "language": language, "commands": len(rows),
                       **score(rows, written), "seconds": seconds})


evaluate(model, "0.6B + LoRA, en")
table(pd.DataFrame(scores), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">language</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">commands</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">valid JSON</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">intent</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">slot F1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">exact</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">seconds</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.6B, instructions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">English</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.990</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.460</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.170</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56.494</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.6B, instructions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Russian</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.924</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.346</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.030</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.010</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">73.703</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">4B, instructions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">English</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.998</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.694</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.344</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.184</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">148.817</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">4B, instructions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Russian</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.632</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.267</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">173.983</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.6B + LoRA, en</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">English</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,974</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.854</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.768</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.655</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">121.610</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.6B + LoRA, en</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Russian</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,974</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.999</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.764</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.430</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.396</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">155.080</td></tr></tbody></table></div>

Один проход по английским командам, несколько минут на T4, десять миллионов обученных параметров, и картина совсем другая. На полном английском тесте дообученная модель на 0,6 млрд разбирает без единой ошибки примерно две команды из трёх, в несколько раз больше, чем модель на 4 млрд с инструкциями, да и отвечает быстрее.

Удивительнее строка с русским. Русских команд адаптер в глаза не видел, и всё же изрядную их долю модель разбирает безошибочно. Навык находить намерение и списывать слова перешёл на язык, который Qwen3 выучила ещё при предобучении.

Для сравнения заглянем в статью о MASSIVE. Многоязычные модели на несколько сотен миллионов параметров, дообученные там целиком, полностью верно разбирают 69,7–72,5 % английских команд, если учить их на всех 51 языке, и 42,6–52,8 % русских, если учить на одном английском (таблица 7 этой статьи).

Нашей модели, у которой за один проход обучили лишь малую долю параметров, до первого промежутка не хватает нескольких процентных пунктов, до второго и того меньше.

Проверим и обещание, что во время работы LoRA обходится даром. Прибавим $$\frac{\alpha}{r}BA$$ к каждой замороженной матрице и уберём обход. Логиты должны остаться прежними с точностью до 16-битного округления.

```python
def merge(model):
    for block in model.layers:
        for part in [block.self_attn, block.mlp]:
            for name in TARGETS:
                layer = getattr(part, name, None)
                if isinstance(layer, LoRA):
                    with torch.no_grad():
                        delta = (layer.B.float() @ layer.A.float()) * layer.scale
                        layer.base.weight += delta.to(layer.base.weight.dtype)
                    setattr(part, name, layer.base)


probe = tok(chat_parts(None)[0] + "wake me up at five am this week" + chat_parts(None)[1],
            add_special_tokens=False).input_ids
x = torch.tensor([probe], device=device)
t = x.shape[1]
causal = torch.ones(t, t, dtype=torch.bool, device=device).tril()
with torch.no_grad():
    before_merge = model(x, torch.arange(t, device=device)[None], causal).float()
    merge(model)
    after_merge = model(x, torch.arange(t, device=device)[None], causal).float()
print("parameters now:", f"{sum(p.numel() for p in model.parameters()):,}")
print("largest logit:", f"{before_merge.abs().max().item():.1f}")
difference = (before_merge - after_merge).abs().max().item()
print("max difference after merging:", f"{difference:.3f}")
```

<pre class="tfs-printed" markdown="0"><code>parameters now: 596,049,920
largest logit: 35.3
max difference after merging: 0.080</code></pre>

После слияния у модели ровно столько же параметров, сколько было до обучения, а логиты сдвинулись лишь настолько, насколько их сдвигает округление новых весов до 16 бит. Адаптер растворился в весах, и модель работает так же быстро, как раньше.

Повторим тот же рецепт, добавив к обучающим командам русские. Вместе с английскими их 23 028, а проход по-прежнему один.

```python
del model
torch.cuda.empty_cache()
model = load_qwen3(REPO, HALF)
start = time.time()
params, history_both = train_lora(model, train_en + train_ru)
print(f"{len(history_both)} steps in {time.time() - start:.0f} s")
evaluate(model, "0.6B + LoRA, en+ru")
table(pd.DataFrame(scores), digits=3)
```

<pre class="tfs-printed" markdown="0"><code>720 steps in 664 s</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">language</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">commands</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">valid JSON</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">intent</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">slot F1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">exact</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">seconds</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.6B, instructions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">English</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.990</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.460</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.170</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56.494</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.6B, instructions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Russian</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.924</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.346</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.030</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.010</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">73.703</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">4B, instructions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">English</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.998</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.694</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.344</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.184</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">148.817</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">4B, instructions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Russian</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.632</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.267</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">173.983</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.6B + LoRA, en</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">English</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,974</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.854</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.768</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.655</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">121.610</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.6B + LoRA, en</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Russian</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,974</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.999</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.764</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.430</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.396</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">155.080</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.6B + LoRA, en+ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">English</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,974</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.869</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.774</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.677</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">122.265</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.6B + LoRA, en+ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Russian</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,974</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.851</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.714</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.622</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">144.666</td></tr></tbody></table></div>

```python
methods = ["0.6B, instructions", "4B, instructions",
           "0.6B + LoRA, en", "0.6B + LoRA, en+ru"]
bar_colors = [COLORS["line"], COLORS["line"], COLORS["enc"], COLORS["enc"]]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
for ax, language, rows in zip(axes, ["English", "Russian"], [sample_en, sample_ru]):
    values = []
    for method in methods:
        written = outputs.get((method, language))
        if written is not None and len(written) > len(rows):  # scored on the whole test set
            written = [written[k] for k in sample]
        values.append(score(rows, written)["exact"] if written is not None else 0)
    ax.barh(methods, values, color=bar_colors)
    for k, value in enumerate(values):
        ax.text(value + 0.01, k, f"{value:.0%}", va="center", color=COLORS["muted"],
                fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_title(f"Exactly right on the same {len(rows)} {language} commands")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
axes[0].invert_yaxis()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/06/ru/output-07.png" alt="Маленькая модель с LoRA обходит большую с инструкциями на обоих языках. Доля полностью верных ответов на одних и тех же 500 командах: по-английски 5 % у модели на 0,6 млрд параметров с инструкциями, 18 % у модели на 4 млрд с инструкциями, 64 % после LoRA на английских командах и 69 % после LoRA на обоих языках. По-русски в том же порядке 1, 13, 37 и 61 %" loading="lazy">

Русские команды подтянули результат на русском почти до английского, а английский ничего не потерял и, пожалуй, даже чуть вырос. Теперь модель на 0,6 млрд параметров подобралась к моделям из статьи, обученным на всех 51 языке: у тех полностью верны 66,2–69,2 % русских команд. И хватило ей одиннадцати минут обучения на бесплатной видеокарте.

Оставшиеся ошибки любопытно почитать, особенно русские, где значение слота стоит в каком-нибудь падеже и списать его нужно ровно в том же.

```python
mistakes = []
for row, written in zip(test_ru, outputs["0.6B + LoRA, en+ru", "Russian"]):
    if score([row], [written])["exact"] < 1:
        mistakes.append({"command": row["utt"], "correct": target(row), "model": written})
random.Random(3).shuffle(mistakes)
table(pd.DataFrame(mistakes[:8]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">command</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">correct</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">у меня встреча в полдень сегодня</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;calendar_set&quot;, &quot;slots&quot;: [[&quot;event_name&quot;, &quot;встреча&quot;], [&quot;timeofday&quot;, &quot;полдень&quot;], [&quot;date&quot;, &quot;сегодня&quot;]]}</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;calendar_query&quot;, &quot;slots&quot;: [[&quot;event_name&quot;, &quot;встреча&quot;], [&quot;timeofday&quot;, &quot;полдень&quot;], [&quot;date&quot;, &quot;сегодня&quot;]]}</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">музыка король и шут</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;play_music&quot;, &quot;slots&quot;: [[&quot;artist_name&quot;, &quot;король и шут&quot;]]}</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;play_music&quot;, &quot;slots&quot;: [[&quot;song_name&quot;, &quot;король и шут&quot;]]}</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">закажи пиццу с колбасками в доминос пицце</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;takeaway_order&quot;, &quot;slots&quot;: [[&quot;food_type&quot;, &quot;пиццу&quot;], [&quot;ingredient&quot;, &quot;колбасками&quot;], [&quot;business_name&quot;, &quot;доминос пицце&quot;]]}</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;takeaway_order&quot;, &quot;slots&quot;: [[&quot;food_type&quot;, &quot;пиццу с колбасками&quot;], [&quot;business_name&quot;, &quot;доминос пицце&quot;]]}</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">какие магазины рядом со мной</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;recommendation_locations&quot;, &quot;slots&quot;: [[&quot;business_type&quot;, &quot;магазины&quot;]]}</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;recommendation_locations&quot;, &quot;slots&quot;: []}</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">где алла пугачева покупает одежду своим детям</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;general_quirky&quot;, &quot;slots&quot;: [[&quot;person&quot;, &quot;алла пугачева&quot;]]}</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;qa_factoid&quot;, &quot;slots&quot;: [[&quot;person&quot;, &quot;алла пугачева&quot;]]}</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">сколько антон готов вложить в мою компанию на собрании которое состоится сегодня в пять двадцать вечера</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;calendar_query&quot;, &quot;slots&quot;: [[&quot;person&quot;, &quot;антон&quot;], [&quot;event_name&quot;, &quot;собрании&quot;], [&quot;date&quot;, &quot;сегодня&quot;], [&quot;time&quot;, &quot;пять двадцать вечера&quot;]]}</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;social_post&quot;, &quot;slots&quot;: [[&quot;person&quot;, &quot;антон&quot;], [&quot;event_name&quot;, &quot;собрании&quot;], [&quot;time&quot;, &quot;пять двадцать вечера&quot;]]}</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">восход в москве по владивостокскому времени</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;datetime_convert&quot;, &quot;slots&quot;: [[&quot;time&quot;, &quot;восход&quot;], [&quot;place_name&quot;, &quot;москве&quot;], [&quot;place_name&quot;, &quot;владивостокскому&quot;]]}</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;datetime_convert&quot;, &quot;slots&quot;: [[&quot;place_name&quot;, &quot;восход&quot;], [&quot;place_name&quot;, &quot;москве&quot;], [&quot;place_name&quot;, &quot;владивостокскому&quot;]]}</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">хочу побольше узнать о ярмарке на этих выходных</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;general_quirky&quot;, &quot;slots&quot;: [[&quot;date&quot;, &quot;на этих выходных&quot;]]}</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">{&quot;intent&quot;: &quot;recommendation_events&quot;, &quot;slots&quot;: [[&quot;event_name&quot;, &quot;ярмарке&quot;], [&quot;date&quot;, &quot;на этих выходных&quot;]]}</td></tr></tbody></table></div>

Падежи ни в одной из этих ошибок не виноваты. Каждое значение модель списывает в том виде, в каком оно стоит в команде: *колбасками*, *москве*, *владивостокскому*. Ошибается она в разметке.

Есть промахи очевидные. Группу «Король и Шут» модель приняла за песню, а *магазины* забыла отметить как вид заведения. Есть споры о границах: заказывают *пиццу с колбасками* или пиццу, а к ней отдельный ингредиент?

А кое-где спорен сам образец. Человек говорит: «у меня встреча в полдень сегодня». Он добавляет встречу или спрашивает о ней? А вопрос, где Алла Пугачёва покупает одежду своим детям, задан в шутку или ради справки?

Часть пути от двух третей верных ответов до всех вымощена такими разногласиями, и никакая модель их не устранит.

## 9. Куда пристроить такую модель
{: id="9-where-these-models-are-the-right-tool"}

Все модели этого урока — декодеры, и различаются они теперь не столько устройством, сколько тем, как расходуют память. Поэтому, выбирая модель, начинайте с конфигурации.

Двум моделям с одинаковым числом параметров на один разговор может понадобиться очень разный объём памяти. Посчитайте головы ключей и значений, размер головы и локальные слои, как мы делали в разделе 3. Сколько пользователей и какой контекст выдержит ваша видеокарта, вы узнаете прежде, чем скачаете хоть один вес.

Урок 8 проделает такой расчёт для T4 и добавит к нему латентное внимание DeepSeek, которое сжимает кэш ещё сильнее.

Для узкой работы с жёстким форматом дешевле всего обойдётся маленькая модель с LoRA. Так можно извлекать данные, распределять запросы, раскладывать тексты по категориям с обоснованием или превращать их в вызовы вашего собственного API.

У нас она обошла модель, которая в семь раз больше и которой задачу объяснили словами, а русскую версию той же работы выучила за несколько минут на примерах.

Адаптер весит несколько десятков мегабайт, поэтому одна базовая модель в памяти справится со множеством разных работ, стоит только сменить адаптер. А если слить его с весами, скорость будет та же, что у базовой модели.

Там, где нужны знания или свободное рассуждение, размер важнее любой уловки из этого урока. Модель на 0,6 млрд параметров знает то, что поместилось в 0,6 млрд чисел. Режим размышлений покупает точность за токены, и на длинной задаче счёт идёт на тысячи.

Сами уловки теперь приняты по умолчанию, и выбирать их вам почти не придётся. Чуть ли не каждая новая модель делит ключи и значения между головами запросов, либо по группам, либо, как DeepSeek, с помощью сжатия. QK-norm стала делом обычным, локальных слоёв всё больше.

Следующий шаг в каждом из этих направлений остался за рамками урока. Модели gpt-oss и две из семейства Qwen3 построены на смеси экспертов и тратят на каждый токен лишь малую часть параметров, о них расскажет урок 7. Длинный контекст и основание RoPE в сто миллионов, которое встретилось нам в разделе 1, разберёт урок 9.

Паспорт Qwen3 и семейное древо с ветвью этого урока:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/06/ru/passport-light.png" width="760" alt="Паспорт Qwen3 умещается на одной карточке. Опубликована в апреле 2025 года командой Qwen из Alibaba, в семействе восемь моделей под лицензией Apache 2.0. Декодер, шесть плотных моделей и две со смесью экспертов. Предобучение: 36 трлн токенов, 119 языков, а отвечать одна и та же модель умеет с размышлениями и без них. Внимание с группами запросов и QK-norm, в модели 0.6B 16 голов запросов и 8 голов ключей и значений по 128. Позиции вращательные с основанием в миллион, скользящего окна нет. RMSNorm перед каждой частью и на каждой голове запросов и ключей. Активация SwiGLU, в 0.6B шириной 3072, без смещений. Словарь: байтовый BPE, 151 936 строк, у маленьких моделей вход и выход связаны. Размеры 0.6B, 1.7B, 4B, 8B, 14B и 32B у плотных, 30B-A3B и 235B-A22B у смесей экспертов. Хороша для работы на своём компьютере, для узких задач после LoRA и для рассуждений. Не годится для фактов, которые ей негде посмотреть" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/06/ru/passport-dark.png" width="760" alt="Паспорт Qwen3 умещается на одной карточке. Опубликована в апреле 2025 года командой Qwen из Alibaba, в семействе восемь моделей под лицензией Apache 2.0. Декодер, шесть плотных моделей и две со смесью экспертов. Предобучение: 36 трлн токенов, 119 языков, а отвечать одна и та же модель умеет с размышлениями и без них. Внимание с группами запросов и QK-norm, в модели 0.6B 16 голов запросов и 8 голов ключей и значений по 128. Позиции вращательные с основанием в миллион, скользящего окна нет. RMSNorm перед каждой частью и на каждой голове запросов и ключей. Активация SwiGLU, в 0.6B шириной 3072, без смещений. Словарь: байтовый BPE, 151 936 строк, у маленьких моделей вход и выход связаны. Размеры 0.6B, 1.7B, 4B, 8B, 14B и 32B у плотных, 30B-A3B и 235B-A22B у смесей экспертов. Хороша для работы на своём компьютере, для узких задач после LoRA и для рассуждений. Не годится для фактов, которые ей негде посмотреть" loading="lazy">

<img class="tfs-figure tfs-light" src="/assets/posts/arch/06/ru/family-light.png" width="760" alt="Современные LLM растут на ветви декодеров. От трансформера 2017 года пошли энкодеры (BERT, от RoBERTa до ModernBERT, эмбеддинги и поиск), декодеры (GPT, современные LLM, смесь экспертов, KV-кэш и MLA, длинный контекст, Mamba и гибриды), энкодер вместе с декодером (T5 и BART, Whisper) и модели не только для текста (ViT, CLIP и SigLIP, картинка и язык, диффузия). Фиолетовым выделен урок 6, бирюзовым пройденные уроки с 1 по 5" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/06/ru/family-dark.png" width="760" alt="Современные LLM растут на ветви декодеров. От трансформера 2017 года пошли энкодеры (BERT, от RoBERTa до ModernBERT, эмбеддинги и поиск), декодеры (GPT, современные LLM, смесь экспертов, KV-кэш и MLA, длинный контекст, Mamba и гибриды), энкодер вместе с декодером (T5 и BART, Whisper) и модели не только для текста (ViT, CLIP и SigLIP, картинка и язык, диффузия). Фиолетовым выделен урок 6, бирюзовым пройденные уроки с 1 по 5" loading="lazy">

## Источники
{: id="references"}

1. {:#ref-1} Shazeer, N. (2019). [Fast Transformer decoding: one write-head is all you need](https://arxiv.org/abs/1911.02150). arXiv:1911.02150. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). [GQA: training generalized multi-query Transformer models from multi-head checkpoints](https://arxiv.org/abs/2305.13245). *EMNLP 2023*. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Dehghani, M., Djolonga, J., Mustafa, B., et al. (2023). [Scaling vision Transformers to 22 billion parameters](https://arxiv.org/abs/2302.05442). *ICML 2023*. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Gemma Team (2024). [Gemma 2: improving open language models at a practical size](https://arxiv.org/abs/2408.00118). arXiv:2408.00118. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Gemma Team (2025). [Gemma 3 technical report](https://arxiv.org/abs/2503.19786). arXiv:2503.19786. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Wortsman, M., Liu, P. J., Xiao, L., et al. (2023). [Small-scale proxies for large-scale Transformer training instabilities](https://arxiv.org/abs/2309.14322). *ICLR 2024*. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Qwen Team (2025). [Qwen3 technical report](https://arxiv.org/abs/2505.09388). arXiv:2505.09388. <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Jiang, A. Q., Sablayrolles, A., Mensch, A., et al. (2023). [Mistral 7B](https://arxiv.org/abs/2310.06825). arXiv:2310.06825. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2023). [Efficient streaming language models with attention sinks](https://arxiv.org/abs/2309.17453). *ICLR 2024*. <a class="ref-back" href="#cite-9" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} OpenAI (2025). [gpt-oss-120b & gpt-oss-20b model card](https://arxiv.org/abs/2508.10925). arXiv:2508.10925. <a class="ref-back" href="#cite-10" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} FitzGerald, J., Hench, C., Peris, C., et al. (2022). [MASSIVE: a 1M-example multilingual natural language understanding dataset with 51 typologically-diverse languages](https://arxiv.org/abs/2204.08582). *ACL 2023*. Данные: [github.com/alexa/massive](https://github.com/alexa/massive), CC BY 4.0. <a class="ref-back" href="#cite-11" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). [LoRA: low-rank adaptation of large language models](https://arxiv.org/abs/2106.09685). *ICLR 2022*. <a class="ref-back" href="#cite-12" aria-label="Вернуться к тексту">&#8617;</a>
13. {:#ref-13} OLMo Team (2024). [2 OLMo 2 furious](https://arxiv.org/abs/2501.00656). arXiv:2501.00656.
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformer-architectures-05-t5/">← Урок 5. T5 и BART с нуля и перевод с английского на SQL</a></p>

{% endraw %}
