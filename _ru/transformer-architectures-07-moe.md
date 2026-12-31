---
layout: post
lang: ru
permalink: /ru/blog/2026/transformer-architectures-07-moe/
title: "Смесь экспертов OLMoE с нуля на PyTorch"
date: 2026-08-24 16:00:00
last_updated: 2026-11-08
description: "В каждом слое OLMoE 64 небольшие сети, но с каждым токеном работают только восемь. Смотрим, какой текст достаётся какой сети и что будет, если часть убрать"
tags: [transformer-architectures, mixture-of-experts, moe, olmoe, routing, llm, pruning]
categories: machine-learning
thumbnail: /assets/posts/arch/07/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/07/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Архитектуры трансформеров от BERT до диффузии</strong> · урок 7 из 15 · <a href="/teaching/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-07-mixture-of-experts">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a07_moe.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">код на GitHub</a></p>

У OLMoE-1B-7B семь миллиардов параметров, а на каждый токен она тратит только миллиард с третью. Как так? В каждом из шестнадцати её слоёв есть 64 небольшие полносвязные сети, их называют *экспертами*. А ещё есть *маршрутизатор*, маленький линейный слой, который выбирает для токена восемь экспертов. Остальные 56 просто не считаются.

Причём какой эксперт для чего нужен, маршрутизатору никто не объяснял. Модель сама до этого дошла, пока училась на пяти триллионах токенов.

Вот за этим и посмотрим. В обычной, плотной (dense) модели каждый токен проходит через все веса, и выбирать там нечего. А тут можно дать модели код на Python и записать, каких экспертов она выбрала. Потом дать русский текст, которого она при обучении почти не видела, и сравнить. Ну и напоследок выкинуть экспертов, которые вам не нужны, и получить модель поменьше.

В [одной из статей блога](https://modelsofmind.com/blog/2026/mixture-of-experts/) я уже собирала смесь экспертов с нуля и сравнивала её с плотными моделями. Но та была маленькая. Теперь возьмём настоящую.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/07/ru/hero-light.png" width="760" alt="В слое OLMoE на один токен работают восемь экспертов из 64. Вектор токена приходит в маршрутизатор, линейный слой, который выставляет оценку каждому эксперту. Softmax превращает оценки в вероятности, и восемь самых больших решают, кому работать. Каждый эксперт устроен как маленькая сеть SwiGLU. Выходы выбранных складываются с весами, равными вероятностям, и к сумме прибавляется вход слоя. Остальные 56 экспертов для этого токена ничего не делают" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/07/ru/hero-dark.png" width="760" alt="В слое OLMoE на один токен работают восемь экспертов из 64. Вектор токена приходит в маршрутизатор, линейный слой, который выставляет оценку каждому эксперту. Softmax превращает оценки в вероятности, и восемь самых больших решают, кому работать. Каждый эксперт устроен как маленькая сеть SwiGLU. Выходы выбранных складываются с весами, равными вероятностям, и к сумме прибавляется вход слоя. Остальные 56 экспертов для этого токена ничего не делают" loading="lazy">

**Что мы сделаем**

1. Посмотрим в конфигурации девяти моделей, от Mixtral до gpt-oss, и увидим, что в них менялось.
2. Напишем четыре маршрутизатора. Спойлер: два из них делают одно и то же.
3. Напишем OLMoE на PyTorch, разложим официальные веса по двум видеокартам и сверим результат с Hugging Face.
4. Дадим модели английский, Python, школьную математику и русский и узнаем, каких экспертов выбирает каждый вид текста.
5. Уберём лишних экспертов и измерим, насколько хуже стала модель.
6. Проверим, как часто соседним токенам нужны одни и те же эксперты. От этого зависит, можно ли держать часть модели вне памяти видеокарты.

**Что понадобится**: две видеокарты. В Kaggle их включают в меню *Settings → Accelerator → GPU T4 x2*. Одной T4 не хватит: веса OLMoE в 16-битных числах занимают почти 14 ГБ. Ноутбук скачает саму OLMoE (14 ГБ), часть русской Википедии (250 МБ) и два небольших набора данных. На двух T4 всё считается минут пять.

## Подготовка
{: id="setup"}

Маленький пакет `tfs` рисует графики и подсвечивает токены. Ещё он определяет, где запущен ноутбук: в Kaggle, в Colab или у вас на компьютере. Всё, чему учит урок, написано в самом ноутбуке.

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
import re
import subprocess
import sys
import sysconfig
import time
from collections import OrderedDict
from html import escape
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from IPython.display import HTML, display
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoTokenizer

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
GPUS = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
HALF = torch.float16 if device == "cuda" else torch.float32  # 16-bit matmuls crawl on a CPU
assert device == "cuda" or SMOKE, "This lesson runs a 7B model: use two GPUs"
for name in GPUS:
    if name != "cpu":
        print(name, torch.cuda.get_device_name(name))
```

<pre class="tfs-printed" markdown="0"><code>cuda:0 Tesla T4
cuda:1 Tesla T4</code></pre>

## 1. Девять смесей в одной таблице
{: id="1-nine-mixtures-side-by-side"}

Быстрее всего понять, как устроена модель, по её `config.json`, мы так уже делали в шестом уроке. Вот девять моделей, которые вышли с декабря 2023 по август 2025 года. Из статей и карточек моделей я добавила ещё два числа: сколько параметров всего и сколько из них работает на одном токене.

```python
# repository, name, released, total / active parameters from the paper or the model card
MOE_MODELS = [
    ("mistralai/Mixtral-8x7B-v0.1", "Mixtral 8x7B", "2023-12", "47B / 13B"),
    ("Qwen/Qwen1.5-MoE-A2.7B", "Qwen1.5-MoE", "2024-03", "14.3B / 2.7B"),
    ("deepseek-ai/DeepSeek-V2-Lite", "DeepSeek-V2-Lite", "2024-05", "15.7B / 2.4B"),
    ("allenai/OLMoE-1B-7B-0924", "OLMoE", "2024-09", "6.9B / 1.3B"),
    ("ibm-granite/granite-3.1-3b-a800m-base", "Granite 3.1 3B", "2024-12", "3.3B / 0.8B"),
    ("deepseek-ai/DeepSeek-V3", "DeepSeek-V3", "2024-12", "671B / 37B"),
    ("Qwen/Qwen3-30B-A3B", "Qwen3-30B-A3B", "2025-04", "30.5B / 3.3B"),
    ("openai/gpt-oss-20b", "gpt-oss-20b", "2025-08", "20.9B / 3.6B"),
    ("openai/gpt-oss-120b", "gpt-oss-120b", "2025-08", "116.8B / 5.1B"),
]


def read_config(repo):
    with open(hf_hub_download(repo, "config.json")) as f:
        return json.load(f)


def first(c, *keys, default=0):
    for key in keys:
        if c.get(key) is not None:
            return c[key]
    return default


def router_order(c):
    kind = c["model_type"]
    if kind in ("granitemoe", "gpt_oss"):
        return "top-k, softmax"
    if c.get("scoring_func") == "sigmoid":
        return "sigmoid + bias, top-k, renormalise"
    renorm = kind == "mixtral" or c.get("norm_topk_prob")
    return "softmax, top-k" + (", renormalise" if renorm else "")


configs = {name: read_config(repo) for repo, name, _, _ in MOE_MODELS}
rows = []
for _, name, released, sizes in MOE_MODELS:
    c = configs[name]
    experts = first(c, "num_local_experts", "num_experts", "n_routed_experts")
    top_k = c["num_experts_per_tok"]
    shared = first(c, "n_shared_experts")
    if c.get("shared_expert_intermediate_size"):
        shared = c["shared_expert_intermediate_size"] // first(c, "moe_intermediate_size")
    rows.append(
        {
            "model": name,
            "released": released,
            "total / active": sizes,
            "layers": c["num_hidden_layers"],
            "dense layers": first(c, "first_k_dense_replace"),
            "experts": experts,
            "per token": top_k,
            "shared": shared,
            "expert width": first(c, "moe_intermediate_size", "intermediate_size"),
            "model width": c["hidden_size"],
            "router": router_order(c),
        }
    )
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">released</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">total / active</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">layers</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">dense layers</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">experts</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">per token</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">shared</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">expert width</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">model width</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">router</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Mixtral 8x7B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2023-12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">47B / 13B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14,336</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">softmax, top-k, renormalise</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen1.5-MoE</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2024-03</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">14.3B / 2.7B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,408</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">softmax, top-k</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DeepSeek-V2-Lite</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2024-05</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">15.7B / 2.4B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,408</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">softmax, top-k</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">OLMoE</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2024-09</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">6.9B / 1.3B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">softmax, top-k</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Granite 3.1 3B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2024-12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3.3B / 0.8B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,536</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">top-k, softmax</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DeepSeek-V3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2024-12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">671B / 37B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7,168</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sigmoid + bias, top-k, renormalise</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3-30B-A3B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2025-04</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">30.5B / 3.3B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">48</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">768</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">softmax, top-k, renormalise</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gpt-oss-20b</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2025-08</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">20.9B / 3.6B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,880</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,880</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">top-k, softmax</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gpt-oss-120b</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2025-08</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">116.8B / 5.1B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,880</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,880</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">top-k, softmax</td></tr></tbody></table></div>

Различаются они вот чем.

*Экспертов стало больше, а сами они стали меньше.* У Mixtral их восемь, каждый размером с полносвязный слой плотной модели, и для токена выбирают двух. У OLMoE, Qwen3 и DeepSeek-V3 экспертов от 64 до 256, они узкие, и выбирают уже восемь.

Зачем мельчить? В DeepSeek объясняют это комбинаторикой. Двух экспертов из шестнадцати можно выбрать 120 способами, а восемь из 64 уже 4 426 165 368 способами<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Dai, D., Deng, C., Zhao, C., et al. (2024). DeepSeekMoE: towards ultimate expert specialization in mixture-of-experts language models. ACL 2024.">1</a>]</sup>. Выбор огромный, и сочетание можно подобрать точнее. Убедило это, правда, не всех: в gpt-oss эксперты снова широкие, их 32 или 128, и токен выбирает только четырёх.

*В некоторых моделях есть эксперты, через которых проходит каждый токен.* В DeepSeek их называют *общими* (shared experts). Они хранят то, что нужно всем токенам, чтобы остальным экспертам не приходилось хранить это каждому у себя. В Qwen1.5-MoE такие эксперты были, а в Qwen3 от них отказались. Авторы OLMoE тоже попробовали и пишут, что «с общим экспертом получается чуть хуже»<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Muennighoff, N., Soldaini, L., Groeneveld, D., et al. (2024). OLMoE: open mixture-of-experts language models. ICLR 2025.">2</a>]</sup>. Ну и не стали.

*Маршрутизаторы считают веса в разном порядке.* Одни берут softmax по всем экспертам и оставляют $$k$$ наибольших вероятностей. Иногда их потом делят на сумму, чтобы вместе снова получилась единица, это называется перенормировкой. Другие сначала оставляют $$k$$ наибольших оценок и только потом берут softmax.

А в DeepSeek-V3 вместо softmax сигмоида, и к ней прибавляют смещение, которое влияет только на выбор экспертов. Важно ли всё это, сейчас и проверим.

Во всём остальном это тот же декодер из шестого урока, просто с другим полносвязным слоем. Внимание, нормализация и позиции от смеси экспертов не зависят.

## 2. Четыре маршрутизатора, и два из них одинаковы
{: id="2-the-router-and-the-experts"}

Для вектора токена $$x$$ слой с экспертами $$E_1, \dots, E_n$$ вычисляет

$$y = \sum_{i \in \mathcal{T}} g_i(x)\, E_i(x),$$

где $$\mathcal{T}$$ — множество из $$k$$ выбранных экспертов, а $$g_i$$ — их веса. Сам маршрутизатор — это одна матрица $$W_r$$, в ней по строке на каждого эксперта, и оценки равны $$s = W_r x$$. Да, и это весь маршрутизатор. Четыре варианта из таблицы различаются только тем, как они получают из $$s$$ набор $$\mathcal{T}$$ и веса $$g$$.

```python
def softmax_topk(s, k):  # OLMoE, Qwen1.5-MoE, DeepSeek-V2-Lite
    weights, chosen = s.softmax(dim=-1).topk(k, dim=-1)
    return weights, chosen


def softmax_topk_renorm(s, k):  # Mixtral, Qwen3
    weights, chosen = softmax_topk(s, k)
    return weights / weights.sum(dim=-1, keepdim=True), chosen


def topk_softmax(s, k):  # Granite, gpt-oss
    top, chosen = s.topk(k, dim=-1)
    return top.softmax(dim=-1), chosen


def sigmoid_bias(s, k, bias):  # DeepSeek-V3: the bias picks the experts, not their weights
    affinity = s.sigmoid()
    chosen = (affinity + bias).topk(k, dim=-1).indices
    weights = affinity.gather(-1, chosen)
    return weights / weights.sum(dim=-1, keepdim=True), chosen


torch.manual_seed(0)
s = torch.randn(1000, 64) * 2  # scores of 1,000 tokens for 64 experts
results = {
    "softmax, top-k": softmax_topk(s, 8),
    "softmax, top-k, renormalise": softmax_topk_renorm(s, 8),
    "top-k, softmax": topk_softmax(s, 8),
    "sigmoid + bias, top-k, renormalise": sigmoid_bias(s, 8, torch.zeros(64)),
}
reference_w, reference_i = results["top-k, softmax"]
rows = []
for name, (w, i) in results.items():
    rows.append(
        {
            "router": name,
            "same experts as top-k, softmax": bool(torch.equal(i, reference_i)),
            "largest weight difference": f"{(w - reference_w).abs().max().item():.2e}",
            "weights sum to": f"{w.sum(dim=-1).mean().item():.3f}",
        }
    )
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">router</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">same experts as top-k, softmax</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">largest weight difference</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">weights sum to</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">softmax, top-k</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2.23e-01</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.744</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">softmax, top-k, renormalise</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1.79e-07</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">top-k, softmax</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.00e+00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1.000</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sigmoid + bias, top-k, renormalise</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8.51e-01</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1.000</td></tr></tbody></table></div>

Все четыре выбрали одних и тех же экспертов, и так будет всегда, пока смещение равно нулю. Softmax и сигмоида не меняют порядок оценок, поэтому $$k$$ наибольших останутся наибольшими. А вот веса получились разные.

Хотя у двух и веса совпали, потому что это одна и та же функция. Возьмите softmax по всем экспертам и поделите $$k$$ наибольших вероятностей на их сумму. Невыбранные эксперты сократятся, и останется softmax по $$k$$ наибольшим оценкам. То есть в Mixtral и Qwen3 маршрутизатор ровно такой же, как в Granite и gpt-oss, просто действия записаны в другом порядке.

А есть модели, где вероятности не перенормируют, и OLMoE среди них. Её восемь весов в сумме дают меньше единицы: остальное досталось экспертам, которых не выбрали.

У сигмоиды DeepSeek-V3 веса третьи. А смещение, которое у нас здесь нулевое, нужно, чтобы реже выбирать самых загруженных экспертов. Сами веса оно не меняет.

Теперь эксперты. Каждый из них — это сеть SwiGLU из пятого урока курса «Трансформеры с нуля», только намного уже, чем в плотной модели. Проще всего посчитать такой слой в лоб: прогнать все токены через всех экспертов, а потом большую часть результатов умножить на ноль. Работает, но обидно.

Поэтому токены группируют по экспертам. Берём пары (токен, эксперт), сортируем их по эксперту и запускаем каждого эксперта один раз, сразу на всех его токенах. Результат умножаем на вес и прибавляем обратно к своему токену.

```python
class Experts(nn.Module):
    """n SwiGLU networks kept as two stacked weights, one row of experts per tensor."""

    def __init__(self, n, width, hidden):
        super().__init__()
        self.gate_up = nn.Parameter(
            torch.empty(n, 2 * hidden, width)
        )  # gate rows, then up rows
        self.down = nn.Parameter(torch.empty(n, width, hidden))

    def run(self, e, x):
        gate, up = (x @ self.gate_up[e].T).chunk(2, dim=-1)
        return (F.silu(gate) * up) @ self.down[e].T


def dispatch(experts, x, weights, chosen):
    """Run each expert once, on the tokens that chose it; add the results back, weighted."""
    k = chosen.shape[-1]
    pairs = chosen.flatten()
    order = pairs.argsort(stable=True)
    tokens = order // k  # the token each sorted pair came from
    w = weights.flatten()[order]
    counts = pairs.bincount(minlength=experts.gate_up.shape[0]).tolist()
    out = torch.zeros_like(x)
    start = 0
    for e, n in enumerate(counts):
        if n:
            rows = tokens[start : start + n]
            out.index_add_(
                0, rows, (experts.run(e, x[rows]) * w[start : start + n, None]).to(x.dtype)
            )
        start += n
    return out


def dense_run(experts, x, weights, chosen):
    """The same layer computed the wasteful way: every expert on every token."""
    n = experts.gate_up.shape[0]
    gate = torch.zeros(x.shape[0], n, dtype=weights.dtype).scatter(1, chosen, weights)
    outputs = torch.stack(
        [experts.run(e, x) for e in range(n)], dim=1
    )  # tokens x experts x width
    return (outputs * gate[..., None]).sum(dim=1)


torch.manual_seed(0)
toy = Experts(64, 256, 128)
nn.init.normal_(toy.gate_up, std=0.05)
nn.init.normal_(toy.down, std=0.05)
x = torch.randn(512, 256)
weights, chosen = softmax_topk(x @ torch.randn(256, 64) * 0.1, 8)
timings = {}
for name, fn in [
    ("every expert on every token", dense_run),
    ("grouped by expert", dispatch),
]:
    start = time.time()
    with torch.no_grad():
        y = fn(toy, x, weights, chosen)
    timings[name] = (time.time() - start, y)
difference = (
    (timings["grouped by expert"][1] - timings["every expert on every token"][1])
    .abs()
    .max()
)
for name, (seconds, _) in timings.items():
    print(f"{name:28} {seconds * 1000:7.1f} ms")
print("max difference:", f"{difference.item():.2e}")
```

<pre class="tfs-printed" markdown="0"><code>every expert on every token    153.9 ms
grouped by expert               63.0 ms
max difference: 5.96e-08</code></pre>

Результаты совпали до последних знаков, которые помещаются в 32-битное число. И даже в этом маленьком примере на обычном процессоре с группировкой получается быстрее. Чем больше экспертов, тем больше разница: в лоб мы считаем всех, а с группировкой только тех восемь, которых выбрал токен.

Бывает, что маршрутизатор почти всегда выбирает одних и тех же экспертов, и с этим приходится бороться. Как именно, я рассказала в той самой статье блога из начала урока.

## 3. OLMoE на PyTorch
{: id="3-olmoe-in-pytorch"}

OLMoE сделали в Allen Institute for AI и выложили вообще всё: веса, обучающие данные, код и журналы обучения. Бери и повторяй. Всего у неё 6,9 млрд параметров, на одном токене работают 1,3 млрд, а обучали её на 5,1 трлн токенов<sup class="cite">[<a href="#ref-2" id="cite-3" data-ref="2" aria-label="Источник 2: Muennighoff, N., Soldaini, L., Groeneveld, D., et al. (2024). OLMoE: open mixture-of-experts language models. ICLR 2025.">2</a>]</sup>. Вот её конфигурация:

```python
REPO = "allenai/OLMoE-1B-7B-0924"
olmoe_config = configs["OLMoE"]
olmoe_config.setdefault("rms_norm_eps", 1e-5)  # not in the config: the library default
keys = [
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "num_experts",
    "num_experts_per_tok",
    "intermediate_size",
    "vocab_size",
    "norm_topk_prob",
    "tie_word_embeddings",
]
for key in keys:
    print(f"{key:22} {olmoe_config[key]}")
print(f"{'rope_theta':22} {olmoe_config.get('rope_theta')}")
```

<pre class="tfs-printed" markdown="0"><code>hidden_size            2048
num_hidden_layers      16
num_attention_heads    16
num_key_value_heads    16
num_experts            64
num_experts_per_tok    8
intermediate_size      1024
vocab_size             50304
norm_topk_prob         False
tie_word_embeddings    False
rope_theta             10000.0</code></pre>

Голов запросов шестнадцать, и голов ключей и значений тоже шестнадцать. Значит, внимание здесь обычное многоголовое, без групп запросов из шестого урока. Запросы и ключи нормализуют (QK-norm), но не так, как в Qwen3: сразу всю проекцию, 2048 чисел, ещё до разделения на головы.

Маршрутизатор берёт softmax по всем 64 экспертам и оставляет восемь наибольших вероятностей, *не* перенормируя их. Поэтому, если он не уверен в выборе, выбранные эксперты и влияют на токен слабее.

Почти весь остальной код взят из шестого урока. Во внимании две поправки: нет групп запросов и нормализуется вся проекция целиком. А третья поправка нужна из-за видеокарты: между слоями остаточный поток хранится в 32-битных числах. OLMoE обучали в формате bfloat16, а T4 умеет только float16, у которого диапазон гораздо меньше. Большие числа накапливаются как раз в остаточном потоке, потому что там складываются выходы всех 32 подслоёв.

```python
class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * x32.to(self.weight.dtype)


def rope_tables(positions, head_dim, theta):
    exponents = torch.arange(0, head_dim, 2, device=positions.device).float() / head_dim
    angles = positions.float()[..., None] / theta**exponents
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos()[:, None], angles.sin()[:, None]


def rotate(x, cos, sin):
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos.to(x.dtype) + rotated * sin.to(x.dtype)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["hidden_size"]
        self.heads = c["num_attention_heads"]
        self.head_dim = d // self.heads
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.q_norm = RMSNorm(
            d, c["rms_norm_eps"]
        )  # over the whole projection, before the heads
        self.k_norm = RMSNorm(d, c["rms_norm_eps"])

    def forward(self, x, cos, sin, mask):
        b, t, _ = x.shape
        shape = (b, t, self.heads, self.head_dim)
        q = rotate(self.q_norm(self.q_proj(x)).view(shape).transpose(1, 2), cos, sin)
        k = rotate(self.k_norm(self.k_proj(x)).view(shape).transpose(1, 2), cos, sin)
        v = self.v_proj(x).view(shape).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o_proj(out.transpose(1, 2).reshape(b, t, -1))


class MoE(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, n = c["hidden_size"], c["num_experts"]
        self.k = c["num_experts_per_tok"]
        self.gate = nn.Linear(d, n, bias=False)  # the router
        self.experts = Experts(n, d, c["intermediate_size"])
        self.keep = None  # section 5: a mask of the experts a pruned model still has
        self.trace = None  # section 4: a list that collects every token's chosen experts

    def forward(self, x):
        b, t, d = x.shape
        flat = x.reshape(-1, d)
        scores = self.gate(flat).float()
        if self.keep is not None:
            scores = scores.masked_fill(~self.keep, float("-inf"))
        weights, chosen = softmax_topk(scores, self.k)  # no renormalisation in OLMoE
        if self.trace is not None:
            self.trace.append(chosen.to(torch.uint8).cpu())
        return dispatch(self.experts, flat, weights, chosen).view(b, t, d)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.input_layernorm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.self_attn = Attention(c)
        self.post_attention_layernorm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.mlp = MoE(c)

    def forward(self, x, cos, sin, mask):  # x: the residual stream, in 32-bit floats
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, mask).float()
        return x + self.mlp(self.post_attention_layernorm(x)).float()


class OLMoE(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.embed_tokens = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.layers = nn.ModuleList([Block(c) for _ in range(c["num_hidden_layers"])])
        self.norm = RMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.lm_head = nn.Linear(c["hidden_size"], c["vocab_size"], bias=False)

    def hidden(self, ids, mask):
        c = self.config
        positions = torch.arange(ids.shape[1], device=ids.device)[None]
        x = self.embed_tokens(ids).float()
        tables = {}
        for layer in self.layers:
            where = layer.input_layernorm.weight.device  # layers may sit on different GPUs
            if where not in tables:
                theta = c.get("rope_theta") or 10000.0
                tables[where] = rope_tables(
                    positions.to(where), c["hidden_size"] // c["num_attention_heads"], theta
                )
            x = layer(x.to(where), *tables[where], mask.to(where))
        return self.norm(x.to(self.norm.weight.device))

    def logits(self, h):
        return self.lm_head(h.to(self.lm_head.weight.device)).float()

    def forward(self, ids, mask):
        return self.logits(self.hidden(ids, mask))
```

В чекпойнте у каждого эксперта три отдельные матрицы, всего 3072 тензора. Мы складываем их в два тензора на слой, так их и хранит `Experts`.

Веса из каждого файла сразу отправляем на нужную видеокарту, поэтому все 14 ГБ ни разу не окажутся в оперативной памяти целиком. Первая половина слоёв будет на первой T4, вторая половина и выходной слой на второй.

```python
def placement(c, gpus):
    n = c["num_hidden_layers"]
    return {i: gpus[i * len(gpus) // n] for i in range(n)}


def checkpoint_files(source):
    if Path(source).is_dir():  # a model saved to disk (the smoke run builds a small one)
        return sorted(str(p) for p in Path(source).glob("*.safetensors"))
    try:
        with open(hf_hub_download(source, "model.safetensors.index.json")) as f:
            names = sorted(set(json.load(f)["weight_map"].values()))
    except Exception:
        names = ["model.safetensors"]
    return [hf_hub_download(source, name) for name in names]


def load_olmoe(source, c, dtype, gpus):
    where = placement(c, gpus)
    with torch.device("meta"):
        model = OLMoE(c)

    def target(key):
        match = re.match(r"layers\.(\d+)\.", key)
        return (
            where[int(match.group(1))]
            if match
            else (gpus[0] if "embed" in key else gpus[-1])
        )

    state, pending = {}, {}
    n = c["num_experts"]
    for path in checkpoint_files(source):
        for key, value in load_file(path).items():
            key = key.removeprefix("model.")
            expert = re.match(
                r"(layers\.\d+\.mlp\.experts)\.(\d+)\.(gate|up|down)_proj\.weight", key
            )
            if expert:  # one expert's matrix: wait for all of them, then stack
                prefix, e, part = expert.group(1), int(expert.group(2)), expert.group(3)
                pending.setdefault(prefix, {})[(e, part)] = value
                parts = pending[prefix]
                if len(parts) == 3 * n:
                    device = target(prefix)
                    gate_up = torch.stack(
                        [
                            torch.cat([parts[(e, "gate")], parts[(e, "up")]])
                            for e in range(n)
                        ]
                    )
                    down = torch.stack([parts[(e, "down")] for e in range(n)])
                    state[prefix + ".gate_up"] = gate_up.to(device, dtype)
                    state[prefix + ".down"] = down.to(device, dtype)
                    del pending[prefix]
                continue
            key = key.replace("experts.gate_up_proj", "experts.gate_up")  # already stacked
            key = key.replace("experts.down_proj", "experts.down")
            state[key] = value.to(target(key), dtype)
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()
```

Проверяем как обычно: даём одни и те же токены нашей модели и модели Hugging Face. Только вот две копии OLMoE на две T4 не поместятся. Поэтому сначала в отдельном процессе запускаем эталон, он сохраняет свои логиты и освобождает память.

```python
tok = AutoTokenizer.from_pretrained(REPO)
text = (
    "The Rhine rises in the Swiss Alps, flows through Lake Constance and along "
    "the French–German border, and reaches the North Sea through a delta in the "
    "Netherlands."
)
check_ids = tok(text, return_tensors="pt").input_ids
torch.save(check_ids, WORK_DIR / "check_ids.pt")

if SMOKE:  # a small OLMoE with random weights stands in for the real one
    from transformers import OlmoeConfig, OlmoeForCausalLM

    small = OlmoeConfig(
        vocab_size=olmoe_config["vocab_size"],
        hidden_size=64,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=16,
        num_experts_per_tok=4,
        eos_token_id=0,
        pad_token_id=1,
    )
    torch.manual_seed(0)
    reference = OlmoeForCausalLM(small).eval()
    SOURCE = WORK_DIR / "olmoe-small"
    reference.save_pretrained(SOURCE)
    with torch.no_grad():
        theirs = reference(check_ids).logits.float()
    olmoe_config = json.loads((SOURCE / "config.json").read_text())
    olmoe_config.setdefault("rope_theta", 10000.0)
else:
    SOURCE = REPO
    script = f"""
import torch
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained(
    "{REPO}", dtype=torch.float16, device_map="auto")
ids = torch.load("{WORK_DIR / "check_ids.pt"}").to("cuda:0")
with torch.no_grad():
    torch.save(model(ids).logits.float().cpu(), "{WORK_DIR / "theirs.pt"}")
"""
    subprocess.run([sys.executable, "-c", script], check=True)
    theirs = torch.load(WORK_DIR / "theirs.pt")

model = load_olmoe(SOURCE, olmoe_config, HALF, GPUS)
t = check_ids.shape[1]
causal = torch.ones(t, t, dtype=torch.bool).tril()
with torch.no_grad():
    ours = model(check_ids.to(GPUS[0]), causal).cpu()
print("tokens:", t)
print("largest logit:", f"{theirs.abs().max().item():.2f}")
print("max difference:", f"{(ours - theirs).abs().max().item():.2e}")
print(
    "same next-token prediction everywhere:",
    bool((ours.argmax(-1) == theirs.argmax(-1)).all()),
)
```

<pre class="tfs-printed" markdown="0"><code>tokens: 35
largest logit: 23.70
max difference: 6.41e-01
same next-token prediction everywhere: True</code></pre>

Следующий токен обе модели на каждой позиции предсказали одинаково. А вот логиты расходятся сильнее, чем в прошлых уроках: до 0,64 при наибольшем логите 23,7. Мы где-то ошиблись? Нет. В пробном прогоне ноутбука маленькая OLMoE со случайными весами считает в 32-битных числах, и там всё совпадает с эталоном до седьмого знака.

Всё дело в округлении. Обе модели считают в 16-битных числах, но у нашей остаточный поток 32-битный, поэтому округляют они по-разному. А в смеси экспертов даже крошечная разница может стать заметной. Бывает, что на восьмое место претендуют два эксперта с почти равными оценками. Тогда выбор зависит от ошибки округления, и токен получает результат совсем другого эксперта.

Посчитаем, где у модели параметры и сколько их нужно одному токену:

```python
parts = {"embeddings and output": 0, "attention": 0, "routers": 0, "experts": 0, "norms": 0}
for name, p in model.named_parameters():
    if "experts" in name:
        parts["experts"] += p.numel()
    elif "mlp.gate" in name:
        parts["routers"] += p.numel()
    elif "self_attn" in name and "norm" not in name:
        parts["attention"] += p.numel()
    elif "embed" in name or "lm_head" in name:
        parts["embeddings and output"] += p.numel()
    else:
        parts["norms"] += p.numel()
total = sum(parts.values())
c = olmoe_config
per_expert = 3 * c["hidden_size"] * c["intermediate_size"]
active = (
    total
    - parts["experts"]
    + c["num_hidden_layers"] * c["num_experts_per_tok"] * per_expert
)
table(
    pd.DataFrame(
        {
            "part": list(parts),
            "parameters": list(parts.values()),
            "share": [f"{n / total:.1%}" for n in parts.values()],
        }
    )
)
print(f"used for one token: {active:,} of {total:,} ({active / total:.0%})")
```

<pre class="tfs-printed" markdown="0"><code>used for one token: 1,282,017,280 of 6,919,161,856 (19%)</code></pre>

OLMoE почти целиком состоит из экспертов, на них приходится 93 % параметров. Каждому токену нужны всё внимание, все эмбеддинги и восьмая часть экспертов. Вместе это пятая часть модели, вот откуда 1B в названии. А маршрутизаторы, которые всё решают, занимают всего по одной матрице из 64 строк на слой.

## 4. Какие эксперты для чего
{: id="4-which-experts-fire"}

Возьмём четыре вида текста. Английский — это статьи Википедии из WikiText-103, как в шестом уроке. Для Python возьмём код его же стандартной библиотеки, она есть на любой машине, где запустится этот ноутбук.

Для математики подойдут 1319 школьных задач с решениями (тестовая часть GSM8K<sup class="cite">[<a href="#ref-3" id="cite-4" data-ref="3" aria-label="Источник 3: Cobbe, K., Kosaraju, V., Bavarian, M., et al. (2021). Training verifiers to solve math word problems. arXiv:2110.14168. Data: GSM8K, MIT licence.">3</a>]</sup>), там английский вперемешку с числами. Ну и русская Википедия.

OLMoE обучали почти только на английском, и это видно уже по токенизатору: русское слово он делит на гораздо большее число токенов, чем английское. Каждый текст режем на окна по 512 токенов. На большей части окон посмотрим, каких экспертов выбирает модель, а несколько отложим для раздела 5.

```python
LENGTH = 64 if SMOKE else 512
CALIBRATION, HELD_OUT = (2, 1) if SMOKE else (48, 16)


def windows(texts, n):
    ids = []
    for text in texts:
        ids.extend(tok(text, add_special_tokens=False).input_ids + [tok.eos_token_id])
        if len(ids) >= n * LENGTH:
            break
    ids = ids[: n * LENGTH]
    return torch.tensor(ids).view(n, LENGTH)


def english_texts():
    name = "wikitext-103-raw-v1/test-00000-of-00001.parquet"
    path = hf_hub_download("Salesforce/wikitext", name, repo_type="dataset")
    return ["".join(pd.read_parquet(path)["text"].tolist())]


def python_texts():
    root = Path(sysconfig.get_paths()["stdlib"])
    modules = [
        "argparse",
        "difflib",
        "fractions",
        "statistics",
        "textwrap",
        "heapq",
        "dataclasses",
        "pathlib",
        "calendar",
        "ipaddress",
        "csv",
        "shlex",
        "string",
        "gettext",
        "tokenize",
    ]
    files = [root / f"{m}.py" for m in modules if (root / f"{m}.py").exists()]
    files += [p for p in sorted(root.glob("json/*.py")) + sorted(root.glob("email/*.py"))]
    return [f.read_text(errors="ignore") for f in files]


def maths_texts():
    path = hf_hub_download(
        "openai/gsm8k", "main/test-00000-of-00001.parquet", repo_type="dataset"
    )
    frame = pd.read_parquet(path)
    # the solutions carry calculator annotations, <<48/2=24>>, that no reader sees
    return [
        q + "\n" + re.sub(r"<<[^>]*>>", "", a) + "\n"
        for q, a in zip(frame.question, frame.answer)
    ]


def russian_texts():
    path = hf_hub_download(
        "wikimedia/wikipedia",
        "20231101.ru/train-00002-of-00021.parquet",
        repo_type="dataset",
    )
    texts = (
        pq.ParquetFile(path).read_row_group(0, columns=["text"]).column("text").to_pylist()
    )
    return [t for t in texts if len(t) > 2000]  # whole articles, not stubs


corpora = {
    "English": english_texts(),
    "Python": python_texts(),
    "maths": maths_texts(),
    "Russian": russian_texts(),
}
DOMAINS = list(corpora)
data = {}
for name, texts in corpora.items():
    all_ids = windows(texts, CALIBRATION + HELD_OUT)
    data[name] = {"calibration": all_ids[:CALIBRATION], "held out": all_ids[CALIBRATION:]}
words = {
    "English": "The river flows through the old town and into the sea.",
    "Russian": "Река течёт через старый город и впадает в море.",
}
for language, sentence in words.items():
    print(
        f"{language:8} {len(sentence.split())} words -> "
        f"{len(tok(sentence).input_ids)} tokens"
    )
print({name: tuple(d["calibration"].shape) for name, d in data.items()})
```

<pre class="tfs-printed" markdown="0"><code>English  11 words -&gt; 12 tokens
Russian  9 words -&gt; 26 tokens
{&#x27;English&#x27;: (48, 512), &#x27;Python&#x27;: (48, 512), &#x27;maths&#x27;: (48, 512), &#x27;Russian&#x27;: (48, 512)}</code></pre>

Включаем в каждом слое запись и пропускаем тексты через модель. Для каждого токена сохранится список: каких восемь экспертов он выбрал в каждом слое.

```python
BATCH = 2 if SMOKE else 8
n_layers, n_experts = olmoe_config["num_hidden_layers"], olmoe_config["num_experts"]


def causal_mask(ids):
    t = ids.shape[1]
    return torch.ones(t, t, dtype=torch.bool).tril()


def route(batches):
    """Every token's chosen experts in every layer: tokens x layers x k."""
    for layer in model.layers:
        layer.mlp.trace = []
    with torch.no_grad():
        for i in range(0, len(batches), BATCH):
            chunk = batches[i : i + BATCH]
            model.hidden(chunk.to(GPUS[0]), causal_mask(chunk))
    traces = torch.stack([torch.cat(layer.mlp.trace) for layer in model.layers], dim=1)
    for layer in model.layers:
        layer.mlp.trace = None
    return traces


start = time.time()
traces = {name: route(d["calibration"]) for name, d in data.items()}
print(
    f"routed {sum(len(t) for t in traces.values()):,} tokens in {time.time() - start:.0f} s"
)

# usage[d, l, e]: the share of domain d's tokens that chose expert e in layer l
usage = np.zeros((len(DOMAINS), n_layers, n_experts))
for d, name in enumerate(DOMAINS):
    t = traces[name].long().numpy()
    for layer in range(n_layers):
        usage[d, layer] = np.bincount(t[:, layer].flatten(), minlength=n_experts) / len(t)
```

<pre class="tfs-printed" markdown="0"><code>routed 98,304 tokens in 18 s</code></pre>

Теперь у нас есть доля токенов, которые выбрали каждого эксперта. Сравним, как часто его выбирает каждый вид текста. Если одинаково часто, эксперту всё равно, с чем работать. Если только один вид, значит, эксперт занят только им. На тепловой карте три слоя, и эксперты в ней отсортированы по виду текста, который выбирает их чаще других.

```python
preference = usage / usage.sum(axis=0, keepdims=True).clip(
    min=1e-9
)  # share per domain, per expert
shades = LinearSegmentedColormap.from_list("share", [COLORS["grid"], COLORS["att"]])
shown_layers = [0, n_layers // 2, n_layers - 1]
fig, axes = plt.subplots(
    len(shown_layers), 1, figsize=(10, 1.15 * len(shown_layers) * len(DOMAINS) / 2.4)
)
for ax, layer in zip(np.atleast_1d(axes), shown_layers):
    p = preference[:, layer]
    order = np.lexsort((-p.max(axis=0), p.argmax(axis=0)))
    ax.imshow(p[:, order], aspect="auto", cmap=shades, vmin=0, vmax=1)
    ax.set_yticks(range(len(DOMAINS)), DOMAINS)
    ax.set_xticks([])
    ax.set_title(
        f"layer {layer}: one column per expert, its use split by kind of text",
        fontsize=10,
        loc="left",
    )
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/07/ru/output-01.png" alt="У каждого вида текста есть свои эксперты, и в глубоких слоях это заметнее. Показаны слои 0, 8 и 15. В каждом столбике один эксперт, в каждой строке один вид текста, и чем темнее клетка, тем большая доля обращений к эксперту приходится на этот вид" loading="lazy">

В первом слое многие эксперты ещё работают со всеми текстами, а в последнем большинство в основном с одним. А вот у русского свои эксперты есть уже в самом первом слое. Ну а что ещё делать с кириллицей? В английском тексте таких токенов просто нет.

Посчитаем специалистов во всех шестнадцати слоях. Специалистом назовём эксперта, которого больше чем в половине случаев выбирает один и тот же вид текста.

```python
threshold = 0.5
specialists = np.stack(
    [
        (preference.argmax(axis=0) == d) & (preference.max(axis=0) > threshold)
        for d in range(len(DOMAINS))
    ]
).sum(axis=2)  # domains x layers
fig, ax = plt.subplots(figsize=(9, 3.4))
bottom = np.zeros(n_layers)
for d, name in enumerate(DOMAINS):
    ax.bar(
        range(n_layers),
        specialists[d],
        bottom=bottom,
        label=name,
        color=[COLORS["enc"], COLORS["att"], COLORS["data"], COLORS["dec"]][d],
    )
    bottom += specialists[d]
ax.set_xlabel("layer")
ax.set_ylabel(f"experts of {n_experts}")
ax.set_title("Experts that get more than half of their use from one kind of text")
ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2))
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/07/ru/output-02.png" alt="В последних слоях больше экспертов, к которым обращается в основном один вид текста. Слева направо идут слои, а высота столбика говорит, сколько экспертов из 64 больше половины обращений получают от одного вида текста; цвет показывает, от какого. В последнем слое таких 36" loading="lazy">

Авторы OLMoE увидели то же самое на своих данных: «эксперты специализируются по областям и по словарю». А вот в Mistral изучали Mixtral и пришли к обратному: «выбор экспертов, по-видимому, больше связан с синтаксисом, чем с предметной областью».

И кто прав? У авторов OLMoE есть объяснение. Mixtral не обучали как смесь с самого начала, её «переделали из Mistral»: взяли одну плотную сеть и скопировали её во всех экспертов. Поэтому эксперты там так и остались похожи друг на друга.

Можно посмотреть и по-другому. Сколько экспертов из 64 нужно, чтобы покрыть большую часть обращений одного вида текста? Если текст выбирает всех одинаково часто, понадобится почти весь слой. Если у него есть свои эксперты, хватит немногих.

```python
def footprint(u, share):
    """How many experts, taken from the most used down, carry `share` of the routing."""
    ordered = np.sort(u)[::-1]
    return int(np.searchsorted(np.cumsum(ordered) / ordered.sum(), share) + 1)


rows = []
for d, name in enumerate(DOMAINS):
    for share in [0.5, 0.9]:
        counts = [footprint(usage[d, layer], share) for layer in range(n_layers)]
        rows.append(
            {
                "text": name,
                "share of routing": f"{share:.0%}",
                "experts needed, fewest layer": min(counts),
                "median layer": int(np.median(counts)),
                "most layer": max(counts),
            }
        )
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">text</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">share of routing</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">experts needed, fewest layer</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">median layer</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">most layer</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">English</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">50%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">21</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">English</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">90%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">47</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">53</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Python</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">50%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Python</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">90%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">33</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">49</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">maths</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">50%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">maths</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">90%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">39</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">51</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Russian</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">50%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">15</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Russian</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">90%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">37</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">45</td></tr></tbody></table></div>

Английскому нужно больше всего экспертов: на половину его обращений уходит от четверти до трети слоя. Python и русскому хватает меньшего, в типичном слое это 7 и 9 экспертов. Но чтобы покрыть 90 % обращений, и им нужна уже половина слоя.

А теперь посмотрим на отдельные токены. Ниже по одному отрывку каждого вида, сначала в первом слое, потом в последнем. Цвет токена показывает, какой вид текста чаще других выбирает его первого эксперта. Что значит каждый цвет, написано в нижней строке.

```python
samples = {
    "English": "The museum opens at nine and closes at six on weekdays.",
    "Python": "for line in open(path):\n    if line.startswith('#'):\n        continue",
    "maths": "She buys 3 boxes of 12 eggs and uses 7, so 36 - 7 = 29 are left.",
    "Russian": "Музей открывается в девять утра и закрывается в шесть вечера.",
}
palette = [COLORS["enc"], COLORS["att"], COLORS["data"], COLORS["dec"]]


def chip(piece, color):
    r, g, b = (int(255 * v) for v in to_rgb(color))
    return (
        f'<span style="background:rgba({r},{g},{b},0.32);border-radius:4px;padding:1px 3px;'
        f'margin:1px;font-family:monospace;white-space:pre">{escape(piece)}</span>'
    )


lines = ['<div style="line-height:2.1">']
for name, sentence in samples.items():
    ids = tok(sentence, return_tensors="pt").input_ids
    trace = route(ids)
    pieces = [tok.decode([i]).replace("\n", "↵") for i in ids[0].tolist()]
    lines.append(f"<div><b>{name}</b></div>")
    for layer in [0, n_layers - 1]:
        chips = []
        for piece, chosen_experts in zip(pieces, trace[:, layer]):
            liked = int(preference[:, layer, int(chosen_experts[0])].argmax())
            chips.append(chip(piece, palette[liked]))
        lines.append(
            f'<div><span style="opacity:0.6">layer {layer}&nbsp;</span>'
            f'{"".join(chips)}</div>'
        )
legend = "".join(chip(d, palette[i]) for i, d in enumerate(DOMAINS))
caption = '<span style="opacity:0.6">the first expert prefers&nbsp;</span>'
lines.append(f"<div>{caption}{legend}</div></div>")
display(HTML("".join(lines)))
```

<div class="tfs-table-wrap"><div style="line-height:2.1"><div><b>English</b></div><div><span style="opacity:0.6">layer 0&nbsp;</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">The</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> museum</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> opens</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> at</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> nine</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> and</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> closes</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> at</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> six</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> on</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> week</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">days</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">.</span></div><div><span style="opacity:0.6">layer 15&nbsp;</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">The</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> museum</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> opens</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> at</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> nine</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> and</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> closes</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> at</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> six</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> on</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> week</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">days</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">.</span></div><div><b>Python</b></div><div><span style="opacity:0.6">layer 0&nbsp;</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">for</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> line</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> in</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> open</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">(</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">path</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">):</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">↵</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">    </span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">if</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> line</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">.</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">start</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">sw</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ith</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">(&#x27;#</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">&#x27;):</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">↵</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">        </span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">continue</span></div><div><span style="opacity:0.6">layer 15&nbsp;</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">for</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> line</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> in</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> open</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">(</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">path</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">):</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">↵</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">    </span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">if</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> line</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">.</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">start</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">sw</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ith</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">(&#x27;#</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">&#x27;):</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">↵</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">        </span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">continue</span></div><div><b>maths</b></div><div><span style="opacity:0.6">layer 0&nbsp;</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">She</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> buys</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> 3</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> boxes</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> of</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> 12</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> eggs</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> and</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> uses</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> 7</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">,</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> so</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> 36</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> -</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> 7</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> =</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> 29</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> are</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> left</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">.</span></div><div><span style="opacity:0.6">layer 15&nbsp;</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">She</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> buys</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> 3</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> boxes</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> of</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> 12</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> eggs</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> and</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> uses</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> 7</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">,</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> so</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> 36</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> -</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> 7</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> =</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> 29</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> are</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> left</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">.</span></div><div><b>Russian</b></div><div><span style="opacity:0.6">layer 0&nbsp;</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">М</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">у</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">з</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ей</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> от</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">к</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ры</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ва</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ется</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> в</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> д</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ев</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ят</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ь</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> у</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">т</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ра</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> и</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> з</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ак</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ры</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ва</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ется</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> в</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> ш</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ест</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ь</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> в</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">еч</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ер</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">а</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">.</span></div><div><span style="opacity:0.6">layer 15&nbsp;</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">М</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">у</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">з</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ей</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> от</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">к</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ры</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ва</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ется</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> в</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> д</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ев</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ят</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ь</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> у</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">т</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ра</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> и</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> з</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ак</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ры</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ва</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ется</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> в</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> ш</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ест</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ь</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre"> в</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">еч</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">ер</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">а</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">.</span></div><div><span style="opacity:0.6">the first expert prefers&nbsp;</span><span style="background:rgba(15,140,126,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">English</span><span style="background:rgba(106,85,216,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">Python</span><span style="background:rgba(194,122,14,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">maths</span><span style="background:rgba(210,63,87,0.32);border-radius:4px;padding:1px 3px;margin:1px;font-family:monospace;white-space:pre">Russian</span></div></div></div>

Почти всё русское предложение попало к экспертам, которых чаще всего выбирает русский. Причём уже в первом слое, где модель знает в основном только то, как токен выглядит.

С кодом на Python в первом слое полная неразбериха, и многие слова уходят к «английским» экспертам. К последнему слою почти всё уже у экспертов по Python. Только переносы строк и отступы почему-то все до одного достались «русским».

Задача по математике в последнем слое попадает в основном к своим экспертам. А вот саму арифметику, то есть `-`, `7` и `=`, забирают эксперты по коду.

Больше половины токенов английского предложения в последнем слое ушло к экспертам по математике. Казалось бы, при чём тут математика? Но задачи тоже написаны по-английски, и предложение о часах работы музея очень похоже на их условия. К тому же цвет показывает только самый частый вид текста, так что «математик» вполне может работать и с обычным английским рассказом.

## 5. Убираем лишних экспертов
{: id="5-a-smaller-model-for-one-kind-of-text"}

Если тексту нужна только часть экспертов, зачем хранить остальных?

Самый простой способ уменьшить модель под одну задачу — обрезка (pruning). В каждом слое оставляем $$N$$ экспертов, которых нужный вид текста чаще всего выбирал на калибровочных окнах. Остальных запрещаем выбирать: перед softmax их оценки станут равны $$-\infty$$. Обучать ничего не нужно. Осталось измерить потерю на отложенном тексте, и на нужном, и на всех остальных.

```python
def loss_on(batches):
    total, count = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(batches), BATCH):
            ids = batches[i : i + BATCH].to(GPUS[0])
            logits = model(ids, causal_mask(ids))
            target = ids[:, 1:].to(logits.device)
            total += F.cross_entropy(
                logits[:, :-1].flatten(0, 1), target.flatten(), reduction="sum"
            ).item()
            count += target.numel()
    return total / count


def prune_for(domain, keep):
    d = DOMAINS.index(domain)
    for layer, block in enumerate(model.layers):
        mask = torch.zeros(n_experts, dtype=torch.bool)
        mask[np.argsort(-usage[d, layer])[:keep]] = True
        block.mlp.keep = mask.to(block.mlp.gate.weight.device)


def unprune():
    for block in model.layers:
        block.mlp.keep = None


KEEP = [n_experts, n_experts // 4 * 3, n_experts // 2, n_experts // 4]
TARGETS = ["Python", "Russian"]
results = []
start = time.time()
unprune()
full = {name: loss_on(data[name]["held out"]) for name in DOMAINS}
for target in TARGETS:
    for keep in KEEP[1:]:
        prune_for(target, keep)
        for name in DOMAINS:
            results.append(
                {
                    "pruned for": target,
                    "experts kept": keep,
                    "text": name,
                    "loss": loss_on(data[name]["held out"]),
                }
            )
unprune()
for target in TARGETS:
    for name in DOMAINS:
        results.append(
            {
                "pruned for": target,
                "experts kept": n_experts,
                "text": name,
                "loss": full[name],
            }
        )
results = pd.DataFrame(results)
print(f"{len(results)} evaluations in {time.time() - start:.0f} s")
table(
    results.pivot_table(
        index=["pruned for", "text"], columns="experts kept", values="loss"
    ).reset_index(),
    digits=3,
)
```

<pre class="tfs-printed" markdown="0"><code>32 evaluations in 45 s</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">pruned for</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">text</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">16</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">32</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">48</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">64</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Python</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">English</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.842</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.672</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.298</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.589</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Python</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Python</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.853</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.895</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.571</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.526</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Python</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Russian</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.749</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.504</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.369</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.861</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Python</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">maths</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.421</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.132</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.145</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.960</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Russian</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">English</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.319</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.771</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.909</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.589</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Russian</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Python</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.251</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.667</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.769</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.526</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Russian</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Russian</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.401</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.203</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.921</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.861</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Russian</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">maths</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.761</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.815</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.151</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.960</td></tr></tbody></table></div>

Числа в шапке таблицы — это сколько экспертов из 64 осталось в слое. Сравнивать потери можно только внутри одной строки: они посчитаны на токен, а русские токены короче английских. На графике те же числа, а под количеством экспертов подписано, сколько памяти заняла бы обрезанная модель.

```python
def gigabytes(keep):
    rest = total - parts["experts"]
    return (rest + parts["experts"] * keep / n_experts) * 2 / 1e9  # 16-bit weights


fig, axes = plt.subplots(1, len(TARGETS), figsize=(10, 3.6), sharey=True)
for ax, target in zip(axes, TARGETS):
    chunk = results[results["pruned for"] == target]
    for d, name in enumerate(DOMAINS):
        line = chunk[chunk.text == name].sort_values("experts kept")
        ax.plot(
            line["experts kept"],
            line["loss"],
            marker="o",
            color=palette[d],
            label=name,
            linewidth=2.4 if name == target else 1.2,
        )
    ax.set_xticks(KEEP, [f"{k}\n{gigabytes(k):.1f} GB" for k in KEEP], fontsize=8)
    ax.set_xlabel("experts kept per layer, and the model's size")
    ax.set_title(f"pruned for {target}", fontsize=10)
axes[0].set_ylabel("loss on held-out text")
axes[0].legend(frameon=False, fontsize=8.5)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/07/ru/output-03.png" alt="Без четверти экспертов модель почти не теряет на том тексте, под который её обрезали. Левый график для обрезки под Python, правый под русский. Вправо растёт число экспертов, оставленных в слое, и вместе с ним размер модели, вверх растёт потеря на отложенном тексте. Когда экспертов остаётся 16, потеря резко вырастает на всех видах текста" loading="lazy">

Хорошо сохранился только тот текст, ради которого всё и делали. Если убрать четверть экспертов, потеря на Python вырастает с 1,53 до 1,57, на русском с 1,86 до 1,92, а на остальных текстах заметно сильнее. А если убрать половину, плохо станет и нужному тексту: 1,90 и 2,20.

Получается, что под одну задачу четверть экспертов можно убрать вообще без обучения и сэкономить четверть памяти, которую они занимают. Захотите убрать больше, придётся модель дообучать.

## 6. Каких экспертов держать в памяти видеокарты
{: id="6-experts-in-and-out-of-gpu-memory"}

Вычислений смесь экспертов требует меньше, а вот памяти столько же. Токену нужны только восемь экспертов, но где-то лежать должны все 64, и так в каждом слое. Можно ли держать часть из них в оперативной памяти или на диске и загружать, когда понадобятся? Смотря как вы пользуетесь моделью.

Допустим, модель обрабатывает сразу целый *батч* токенов. Если бы маршрутизатор выбирал экспертов равномерно, то $$B$$ токенам, каждый из которых выбирает $$k$$ экспертов из $$E$$, в среднем понадобилось бы

$$E \left(1 - \left(1 - \frac{k}{E}\right)^{B}\right)$$

экспертов в слое. То есть уже нескольким десяткам токенов нужны почти все. Но выбор-то неравномерный. Записи у нас остались, так что просто измерим.

```python
mixed = torch.cat(
    [traces[name] for name in DOMAINS]
)  # every routed token, of all four kinds
rng = np.random.default_rng(0)
sizes = [1, 2, 4, 8, 16, 32, 64, 128]
touched_real, touched_one = [], []
for b in sizes:
    picks = [mixed[rng.choice(len(mixed), b, replace=False)].long() for _ in range(50)]
    touched_real.append(
        np.mean(
            [
                [len(set(p[:, layer].flatten().tolist())) for layer in range(n_layers)]
                for p in picks
            ]
        )
    )
    one = traces["Python"]
    picks = [one[rng.choice(len(one), b, replace=False)].long() for _ in range(50)]
    touched_one.append(
        np.mean(
            [
                [len(set(p[:, layer].flatten().tolist())) for layer in range(n_layers)]
                for p in picks
            ]
        )
    )
k = olmoe_config["num_experts_per_tok"]
uniform = [n_experts * (1 - (1 - k / n_experts) ** b) for b in sizes]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
ax.plot(
    sizes,
    uniform,
    color=COLORS["line"],
    linestyle="--",
    label="uniform routing, the formula",
)
ax.plot(
    sizes,
    touched_real,
    marker="o",
    color=COLORS["enc"],
    label="OLMoE, tokens of all four kinds",
)
ax.plot(
    sizes, touched_one, marker="o", color=COLORS["att"], label="OLMoE, Python tokens only"
)
ax.set_xscale("log", base=2)
ax.set_xticks(sizes, [str(s) for s in sizes])
ax.set_xlabel("tokens in the batch")
ax.set_ylabel("experts touched per layer")
ax.set_title(f"How many of the {n_experts} experts a batch needs")
ax.legend(frameon=False, fontsize=8.5)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/07/ru/output-04.png" alt="Настоящим токенам нужно меньше экспертов, чем при равномерной маршрутизации. Слева направо растёт число токенов в батче, снизу вверх число экспертов из 64, которые понадобились им в слое. Пунктиром показана формула, сплошными линиями токены всех четырёх видов вперемешку и токены одного лишь кода на Python, которым экспертов нужно меньше всего" loading="lazy">

Экспертов нужно меньше, чем получается по формуле, потому что токены одного вида выбирают одних и тех же. Но если тексты разные, уже нескольким десяткам токенов нужна большая часть каждого слоя. Поэтому, когда видеокарта отвечает сразу десяткам людей или читает чей-то длинный промпт, в быстрой памяти приходится держать всех.

В DeepSeek просто раздали экспертов разным видеокартам. В техническом отчёте описано, как модель генерирует текст на 320 видеокартах. От каждого слоя «на каждой видеокарте размещён только один эксперт», и работы ему хватает: он получает полный батч токенов<sup class="cite">[<a href="#ref-4" id="cite-5" data-ref="4" aria-label="Источник 4: DeepSeek-AI (2024). DeepSeek-V3 technical report. arXiv:2412.19437.">4</a>]</sup>. Триста двадцать видеокарт, да.

Дома всё иначе. Модель пишет текст для вас одного, токен за токеном. Как часто следующему токену нужен эксперт, которого уже загрузили для предыдущих?

Сделаем в памяти видеокарты кэш на $$C$$ экспертов в каждом слое. Когда понадобится новый эксперт, удаляем того, которого дольше всех не выбирали (least recently used, LRU). И считаем, как часто нужный эксперт уже есть в кэше.

```python
def lru_hit_rate(trace, capacity):
    hits = total = 0
    for layer in range(trace.shape[1]):
        cache = OrderedDict()
        for chosen_experts in trace[:, layer].tolist():
            for e in chosen_experts:
                total += 1
                if e in cache:
                    hits += 1
                    cache.move_to_end(e)
                else:
                    cache[e] = True
                    if len(cache) > capacity:
                        cache.popitem(last=False)
    return hits / total


capacities = [8, 16, 24, 32, 48]
sequence = {
    name: traces[name][: 4 * LENGTH] for name in DOMAINS
}  # four windows in reading order
random_trace = torch.stack(
    [
        torch.stack([torch.randperm(n_experts)[:k] for _ in range(n_layers)])
        for _ in range(4 * LENGTH)
    ]
)
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for d, name in enumerate(DOMAINS):
    ax.plot(
        capacities,
        [lru_hit_rate(sequence[name], c) for c in capacities],
        marker="o",
        color=palette[d],
        label=name,
    )
ax.plot(
    capacities,
    [lru_hit_rate(random_trace, c) for c in capacities],
    linestyle="--",
    color=COLORS["line"],
    label="uniform routing",
)
ax.set_xlabel(f"experts kept in GPU memory per layer, of {n_experts}")
ax.set_ylabel("share of expert uses already in memory")
ax.set_title("A least-recently-used cache of experts, one token at a time")
ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=8.5)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/07/ru/output-05.png" alt="Настоящим токенам нужный эксперт попадается в кэше гораздо чаще, чем при равномерной маршрутизации. Слева направо растёт число экспертов из 64, которых слой держит в памяти видеокарты, снизу вверх доля обращений, когда эксперт уже там. Выше всех идут русский и Python, пунктиром показана равномерная маршрутизация" loading="lazy">

Соседние токены одного текста часто выбирают одних и тех же экспертов. Поэтому, даже если в кэш помещается только четверть слоя, там уже есть от половины до двух третей экспертов, которые нужны следующему токену. При случайном выборе было бы в два-три раза меньше.

Так и запускают большие смеси экспертов на маленьких видеокартах, это называется выгрузкой (offloading). Нужные эксперты лежат на видеокарте, остальные в оперативной памяти, и каждый раз, когда эксперта в кэше нет, его веса приходится пересылать.

## 7. Кому нужна смесь экспертов
{: id="7-where-mixtures-are-the-right-tool"}

Смесь экспертов считает как маленькая модель, а памяти занимает как большая.

Если пользователей много, это выгодно. Батч большой, у каждого эксперта есть работа, а память распределена по множеству видеокарт. Поэтому крупнейшие открытые модели последних двух лет, DeepSeek-V3, Qwen3-235B, Kimi K2 и gpt-oss-120b, — это смеси экспертов.

Если видеокарта одна и пользователь один, всё уже не так радужно. В памяти лежат 7 млрд параметров, а работают 1,3 млрд. Плотная модель такого же размера использовала бы на каждом токене все свои параметры. Правда, и считала бы дольше.

Дома смесь экспертов имеет смысл, если память у вас и так есть или если лишних экспертов можно выгрузить. Ну или если вам нужен только один вид текста. Тогда их можно вообще убрать, как в разделе 5, и ничего не обучать.

Если захотите такую модель дообучить, маршрутизатор лучше заморозить. На узком наборе данных он легко разучится распределять токены по экспертам.

И коротко всё об OLMoE:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/07/ru/passport-light.png" width="760" alt="Главное об OLMoE, смеси экспертов, у которой открыто всё. Опубликована в сентябре 2024 года в Allen Institute for AI вместе с весами, данными, кодом и журналами обучения, лицензия Apache 2.0. Декодер со смесью экспертов, 6,9 млрд параметров, 1,3 млрд работают на одном токене. Предобучение: 5,1 трлн токенов, в основном английских. Внимание многоголовое, 16 голов по 128, QK-norm на проекциях запросов и ключей целиком. Позиции вращательные, основание 10 000. Эксперты: 64 сети SwiGLU шириной 1024 в каждом из 16 слоёв, 8 на токен, общих нет. Маршрутизатор: softmax по всем экспертам, 8 лучших, без перенормировки. Словарь: 50 304 токена, вход и выход не связаны. Хороша для изучения маршрутизации и для английского по цене модели на 1 млрд параметров. Не годится для языков, которых почти не видела, и для контекстов длиннее 4096 токенов" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/07/ru/passport-dark.png" width="760" alt="Главное об OLMoE, смеси экспертов, у которой открыто всё. Опубликована в сентябре 2024 года в Allen Institute for AI вместе с весами, данными, кодом и журналами обучения, лицензия Apache 2.0. Декодер со смесью экспертов, 6,9 млрд параметров, 1,3 млрд работают на одном токене. Предобучение: 5,1 трлн токенов, в основном английских. Внимание многоголовое, 16 голов по 128, QK-norm на проекциях запросов и ключей целиком. Позиции вращательные, основание 10 000. Эксперты: 64 сети SwiGLU шириной 1024 в каждом из 16 слоёв, 8 на токен, общих нет. Маршрутизатор: softmax по всем экспертам, 8 лучших, без перенормировки. Словарь: 50 304 токена, вход и выход не связаны. Хороша для изучения маршрутизации и для английского по цене модели на 1 млрд параметров. Не годится для языков, которых почти не видела, и для контекстов длиннее 4096 токенов" loading="lazy">

## Источники
{: id="references"}

1. {:#ref-1} Dai, D., Deng, C., Zhao, C., et al. (2024). [DeepSeekMoE: towards ultimate expert specialization in mixture-of-experts language models](https://arxiv.org/abs/2401.06066). *ACL 2024*. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Muennighoff, N., Soldaini, L., Groeneveld, D., et al. (2024). [OLMoE: open mixture-of-experts language models](https://arxiv.org/abs/2409.02060). *ICLR 2025*. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Cobbe, K., Kosaraju, V., Bavarian, M., et al. (2021). [Training verifiers to solve math word problems](https://arxiv.org/abs/2110.14168). arXiv:2110.14168. Данные: GSM8K, лицензия MIT. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} DeepSeek-AI (2024). [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437). arXiv:2412.19437. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Shazeer, N., Mirhoseini, A., Maziarz, K., et al. (2017). [Outrageously large neural networks: the sparsely-gated mixture-of-experts layer](https://arxiv.org/abs/1701.06538). *ICLR 2017*.
6. {:#ref-6} Lepikhin, D., Lee, H., Xu, Y., et al. (2020). [GShard: scaling giant models with conditional computation and automatic sharding](https://arxiv.org/abs/2006.16668). *ICLR 2021*.
7. {:#ref-7} Fedus, W., Zoph, B., & Shazeer, N. (2021). [Switch Transformers: scaling to trillion parameter models with simple and efficient sparsity](https://arxiv.org/abs/2101.03961). *JMLR 2022*.
8. {:#ref-8} Zoph, B., Bello, I., Kumar, S., et al. (2022). [ST-MoE: designing stable and transferable sparse expert models](https://arxiv.org/abs/2202.08906). arXiv:2202.08906.
9. {:#ref-9} Jiang, A. Q., Sablayrolles, A., Roux, A., et al. (2024). [Mixtral of experts](https://arxiv.org/abs/2401.04088). arXiv:2401.04088.
10. {:#ref-10} Qwen Team (2025). [Qwen3 technical report](https://arxiv.org/abs/2505.09388). arXiv:2505.09388.
11. {:#ref-11} OpenAI (2025). [gpt-oss-120b & gpt-oss-20b model card](https://arxiv.org/abs/2508.10925). arXiv:2508.10925.
{: .tfs-refs}

{% endraw %}
