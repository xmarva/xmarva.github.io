---
layout: post
lang: ru
permalink: /ru/blog/2026/transformer-architectures-08-kv/
title: "Во что обходится KV-кэш и как на нём экономит DeepSeek"
date: 2026-09-10 17:00:00
last_updated: 2026-11-08
description: "Сколько памяти занимает один токен в KV-кэше десяти моделей и как эту цену сбивает латентное внимание (MLA). Код с нуля, MiniCPM3-4B и замеры на T4"
tags: [transformer-architectures, kv-cache, mla, multi-head-latent-attention, deepseek, gqa, minicpm3, llm]
categories: machine-learning
thumbnail: /assets/posts/arch/08/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/08/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Архитектуры трансформеров от BERT до диффузии</strong> · урок 8 из 15 · <a href="/teaching/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-08-kv-cache-and-mla">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a08_kv.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">код на GitHub</a></p>

Пока вы беседуете с языковой моделью, она не забывает ни слова. От каждого прочитанного токена в каждом слое остаются ключ и значение, и лежат они в памяти видеокарты до самого конца разговора. Это и есть KV-кэш, и обходится он недёшево.

Счёт за него мы уже видели в уроке 6 и там же познакомились с двумя первыми способами его убавить: раздать одни и те же ключи и значения нескольким головам запросов и не давать части слоёв заглядывать далеко назад.

Третий способ, самый дерзкий, в 2024 году предложила DeepSeek: ключей и значений не хранить вообще. От токена остаётся короткий вектор, *латент* (latent), по которому в нужную минуту заново вычисляют ключ и значение для любой головы.

У DeepSeek-V3 целых 128 голов запросов и 61 слой, а токен занимает в её кэше примерно вдвое меньше места, чем у Llama 3.1 8B, модели в восемьдесят раз меньшей. Приём называется *многоголовым латентным вниманием* (multi-head latent attention, MLA), и ему отдана большая часть урока.

Мы напишем его с нуля, выясним, почему с позициями ему приходится хитрить, загрузим небольшую модель, которая на нём построена, и измерим на T4, что оно сберегает и чем за это приходится платить.

Потом попробуем превратить в латентную модель Qwen3 из урока 6, причём безо всякого обучения. А под конец разберём два средства, которые годятся для любой модели: записывать числа покороче и раскладывать кэш по страницам, как операционная система раскладывает память.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/08/ru/hero-light.png" width="760" alt="Сколько чисел один токен оставляет в кэше слоя при четырёх видах внимания. Полосы нарисованы в одном масштабе и посчитаны для 32 голов запросов по 128 чисел. Обычное внимание со многими головами хранит ключ и значение для каждой головы, всего 8192 числа. При восьми группах запросов остаются ключ и значение на группу, 2048 чисел. Внимание со многими запросами обходится одним ключом и одним значением на всех, это 256 чисел. Латентное хранит сжатый вектор из 512 чисел и вращательный ключ из 64, и по этим 576 числам восстанавливаются ключ и значение любой головы" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/08/ru/hero-dark.png" width="760" alt="Сколько чисел один токен оставляет в кэше слоя при четырёх видах внимания. Полосы нарисованы в одном масштабе и посчитаны для 32 голов запросов по 128 чисел. Обычное внимание со многими головами хранит ключ и значение для каждой головы, всего 8192 числа. При восьми группах запросов остаются ключ и значение на группу, 2048 чисел. Внимание со многими запросами обходится одним ключом и одним значением на всех, это 256 чисел. Латентное хранит сжатый вектор из 512 чисел и вращательный ключ из 64, и по этим 576 числам восстанавливаются ключ и значение любой головы" loading="lazy">

**Что мы сделаем**

1. Посчитаем, во что обходится один токен в кэше десяти моделей и сколько разговоров с такими кэшами поместилось бы на T4.
2. Напишем многоголовое латентное внимание в двух видах, один из которых восстанавливает ключи и значения, а другой прекрасно без них обходится, и проверим, что ответы у них одинаковые.
3. Покажем на числах, почему второй вид не уживается с вращательными позициями и как их помирила DeepSeek.
4. Напишем MiniCPM3-4B, модель с латентным вниманием, которая помещается на T4, загрузим в неё официальные веса и сверимся с Hugging Face.
5. Измерим, контекст какой длины влезает в память с латентным кэшем, а какой с кэшем восстановленных ключей и значений, и сколько времени в каждом случае уходит на новый токен.
6. Без обучения, двумя способами, сожмём Qwen3 из урока 6 в латентную модель, а потом урежем биты в её кэше.

**Что понадобится**: видеокарта. В Kaggle её включают в меню *Settings → Accelerator → GPU*, а в Colab в меню *Runtime → Change runtime type → T4 GPU*. Ноутбук скачает MiniCPM3-4B (8 ГБ) и Qwen3-0.6B (1,5 ГБ) и проработает на T4 около десяти минут.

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
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
HALF = torch.float16 if device == "cuda" else torch.float32  # 16-bit matmuls crawl on a CPU
assert device == "cuda" or SMOKE, "This lesson runs a 4B model: use a GPU"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Сколько стоит один токен
{: id="1-what-a-token-costs"}

У моделей из урока 6 цена токена получается простым умножением. Перемножить надо двойку (ключ и значение), число слоёв $$L$$, число голов ключей и значений $$n_{kv}$$, размер головы $$d_h$$ и число байт $$b$$, которое занимает каждое число:

$$\text{байт на токен} = 2 \cdot L \cdot n_{kv} \cdot d_h \cdot b.$$

Модель с латентным вниманием держит в каждом слое один сжатый вектор из $$d_c$$ чисел и один вращательный ключ из $$d_h^R$$ чисел, общий для всех голов:

$$\text{байт на токен} = (d_c + d_h^R) \cdot L \cdot b.$$

Возьмём конфигурации десяти моделей и посчитаем кэш каждой без всяких скидок: все слои идут в счёт целиком.

```python
CACHE_MODELS = [  # repository, name; Llama and Gemma from Unsloth's public copies
    ("unsloth/Meta-Llama-3.1-8B", "Llama 3.1 8B"),
    ("mistralai/Mistral-7B-v0.1", "Mistral 7B"),
    ("Qwen/Qwen3-8B", "Qwen3 8B"),
    ("unsloth/gemma-3-27b-pt", "Gemma 3 27B"),
    ("deepseek-ai/deepseek-llm-67b-base", "DeepSeek 67B"),
    ("deepseek-ai/DeepSeek-V2-Lite", "DeepSeek-V2-Lite"),
    ("deepseek-ai/DeepSeek-V2", "DeepSeek-V2"),
    ("deepseek-ai/DeepSeek-V3", "DeepSeek-V3"),
    ("moonshotai/Kimi-K2-Instruct", "Kimi K2"),
    ("openbmb/MiniCPM3-4B", "MiniCPM3 4B"),
]


def read_config(repo):
    with open(hf_hub_download(repo, "config.json")) as f:
        c = json.load(f)
    return c.get("text_config", c)


def cache_elements(c):
    """Numbers kept per token, all layers."""
    layers = c["num_hidden_layers"]
    if c.get("kv_lora_rank"):
        return (c["kv_lora_rank"] + c["qk_rope_head_dim"]) * layers
    head = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
    return 2 * layers * c.get("num_key_value_heads", c["num_attention_heads"]) * head


configs = {name: read_config(repo) for repo, name in CACHE_MODELS}
CHAT = 8192  # tokens in one conversation
rows = []
for _, name in CACHE_MODELS:
    c = configs[name]
    per_token = cache_elements(c) * 2  # 16-bit numbers
    latent = bool(c.get("kv_lora_rank"))
    rows.append(
        {
            "model": name,
            "layers": c["num_hidden_layers"],
            "query heads": c["num_attention_heads"],
            "kept per layer": (
                f"latent {c['kv_lora_rank']} + rope {c['qk_rope_head_dim']}"
                if latent
                else f"{c.get('num_key_value_heads', c['num_attention_heads'])} kv heads"
            ),
            "KiB per token": per_token / 1024,
            "GB per 8k chat": per_token * CHAT / 1e9,
            "8k chats in 10 GB": int(10e9 // (per_token * CHAT)),
        }
    )
budget = pd.DataFrame(rows)
table(budget, digits=1)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">layers</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">query heads</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">kept per layer</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">KiB per token</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">GB per 8k chat</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">8k chats in 10 GB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Llama 3.1 8B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 kv heads</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Mistral 7B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 kv heads</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen3 8B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">36</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 kv heads</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">144.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Gemma 3 27B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">62</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">16 kv heads</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">496.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DeepSeek 67B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8 kv heads</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">380.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DeepSeek-V2-Lite</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">latent 512 + rope 64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30.4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">39</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DeepSeek-V2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">latent 512 + rope 64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">67.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DeepSeek-V3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">latent 512 + rope 64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">68.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Kimi K2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">latent 512 + rope 64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">68.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MiniCPM3 4B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">62</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">latent 256 + rope 32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34.9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34</td></tr></tbody></table></div>

Разброс велик. Плотные модели из урока 6 держатся тесной кучкой, и только Gemma 3 27B вырвалась далеко вперёд, да и то потому, что скидку на локальные слои мы ей не дали. На деле они помнят лишь своё окно, как мы видели в уроке 6, и настоящий кэш у Gemma гораздо меньше.

Латентные модели — совсем другое дело. DeepSeek-V3 при всех своих 128 головах запросов и 61 слое хранит на токен примерно половину того, что хранит Llama 3.1 8B, а MiniCPM3 обходится четвертью.

Сама DeepSeek называет число ещё внушительнее: по сравнению с DeepSeek 67B кэш «уменьшен на 93,3 %». Мы пересчитали по конфигурациям, и у нас латентное внимание убирает примерно четыре пятых. Остальное до обещанных 93,3 % добирают битами: на каждое число в кэше их оставляют примерно шесть, о чём статья сообщает несколькими разделами позже.

Откуда в последнем столбце 10 ГБ? Примерно столько остаётся на T4, когда в неё загружена модель на 4 миллиарда параметров в 16-битных числах. Так что столбец `8k chats in 10 GB` отвечает на вопрос, сколько человек могли бы разговаривать с такой моделью одновременно, будь у неё кэш той или иной архитектуры. Каждому разговору отведено по 8 тысяч токенов.

## 2. Латентное внимание
{: id="2-latent-attention"}

В статье о DeepSeek-V2 латентное внимание расписано на дюжину формул<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: DeepSeek-AI (2024). DeepSeek-V2: a strong, economical, and efficient mixture-of-experts language model. arXiv:2405.04434.">1</a>]</sup>, но начинается всё с одной мысли: ключи и значения всех голов можно получить из одного сжатого вектора. Для токена со скрытым состоянием $$h_t$$ это выглядит так:

$$c_t^{KV} = W^{DKV} h_t,$$

$$k_t^C = W^{UK} c_t^{KV}, \qquad v_t^C = W^{UV} c_t^{KV},$$

где в $$c_t^{KV}$$ всего $$d_c$$ чисел, намного меньше, чем $$2 n_h d_h$$ в ключах и значениях, которые он заменяет. «MLA достаточно хранить в кэше $$c_t^{KV}$$», пишут авторы и тут же идут дальше: «поскольку $$W^{UK}$$ можно влить в $$W^Q$$, а $$W^{UV}$$ в $$W^O$$, ключи и значения для внимания можно даже не вычислять».

Такое вливание называется *поглощением* (absorption), и всё оно умещается в одну строку алгебры. В одной голове оценка для запроса $$q_t$$ и ключа $$k_j = W^{UK} c_j$$ равна

$$q_t^\top k_j = q_t^\top W^{UK} c_j = \big((W^{UK})^\top q_t\big)^\top c_j,$$

а значит, восстанавливать ключ каждого токена из кэша незачем. Достаточно один раз перенести в латентное пространство сам запрос и сравнить его с сохранёнными латентами напрямую. На выходе из слоя проходит тот же приём. Смесь значений равна смеси латентов, умноженной на $$W^{UV}$$, поэтому умножить на $$W^{UV}$$ можно уже после смешивания, а можно и заранее слить эту матрицу с выходной проекцией.

Позиции живут отдельно, а почему, объяснит раздел 3. Каждой голове добавляют ещё несколько измерений запроса, на все головы заводят ещё один общий ключ $$k_t^R$$, и эту добавку поворачивает RoPE. В кэш ложатся $$c_t^{KV}$$ и $$k_t^R$$. Ниже весь слой, написанный так, чтобы одни и те же веса могли работать обоими способами.

```python
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return self.weight * x32.to(self.weight.dtype)


def rotate(x, cos, sin):
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos.to(x.dtype) + rotated * sin.to(x.dtype)


class LatentCache:
    """What latent attention keeps per token: the latent and the shared rotary key."""

    def __init__(self):
        self.c, self.k_rope = None, None

    def add(self, c, k_rope):
        if self.c is not None:
            c, k_rope = (
                torch.cat([self.c, c], dim=1),
                torch.cat([self.k_rope, k_rope], dim=2),
            )
        self.c, self.k_rope = c, k_rope
        return c, k_rope

    def bytes(self):
        return (
            self.c.numel() * self.c.element_size()
            + self.k_rope.numel() * self.k_rope.element_size()
        )


class ExpandedCache:
    """What a plain cache would keep: every head's key and value, rebuilt."""

    def __init__(self):
        self.k, self.v = None, None

    def add(self, k, v):
        if self.k is not None:
            k, v = torch.cat([self.k, k], dim=2), torch.cat([self.v, v], dim=2)
        self.k, self.v = k, v
        return k, v

    def bytes(self):
        return (
            self.k.numel() * self.k.element_size() + self.v.numel() * self.v.element_size()
        )


class MLA(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, self.heads = c["hidden_size"], c["num_attention_heads"]
        self.nope, self.rope = c["qk_nope_head_dim"], c["qk_rope_head_dim"]
        self.v_dim = (
            c.get("v_head_dim") or d // self.heads
        )  # MiniCPM3's config leaves it out
        self.rank = c["kv_lora_rank"]
        q_rank = c["q_lora_rank"]
        eps = c.get("rms_norm_eps", 1e-5)
        self.q_a_proj = nn.Linear(d, q_rank, bias=False)  # queries are compressed too
        self.q_a_layernorm = RMSNorm(q_rank, eps)
        self.q_b_proj = nn.Linear(q_rank, self.heads * (self.nope + self.rope), bias=False)
        self.kv_a_proj_with_mqa = nn.Linear(
            d, self.rank + self.rope, bias=False
        )  # c and k_rope
        self.kv_a_layernorm = RMSNorm(self.rank, eps)
        self.kv_b_proj = nn.Linear(
            self.rank, self.heads * (self.nope + self.v_dim), bias=False
        )
        self.o_proj = nn.Linear(self.heads * self.v_dim, d, bias=False)
        self.scale = (self.nope + self.rope) ** -0.5

    def queries(self, x, cos, sin):
        b, t, _ = x.shape
        q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))
        q = q.view(b, t, self.heads, self.nope + self.rope).transpose(1, 2)
        q_nope, q_rope = q.split([self.nope, self.rope], dim=-1)
        return q_nope, rotate(q_rope, cos, sin)

    def latents(self, x, cos, sin):
        b, t, _ = x.shape
        c, k_rope = self.kv_a_proj_with_mqa(x).split([self.rank, self.rope], dim=-1)
        k_rope = rotate(k_rope.view(b, t, 1, self.rope).transpose(1, 2), cos, sin)
        return self.kv_a_layernorm(c), k_rope  # b x t x rank, and b x 1 x t x rope

    def up(self):
        """W_UK and W_UV, one block per head: heads x (nope + v) x rank."""
        return self.kv_b_proj.weight.view(self.heads, self.nope + self.v_dim, self.rank)

    def expand(self, c, k_rope):
        b, t, _ = c.shape
        kv = (
            self.kv_b_proj(c).view(b, t, self.heads, self.nope + self.v_dim).transpose(1, 2)
        )
        k_nope, v = kv.split([self.nope, self.v_dim], dim=-1)
        k = torch.cat([k_nope, k_rope.expand(-1, self.heads, -1, -1)], dim=-1)
        return k, v

    def forward(self, x, cos, sin, mask, cache=None, absorb=False):
        b, t, _ = x.shape
        q_nope, q_rope = self.queries(x, cos, sin)
        c, k_rope = self.latents(x, cos, sin)
        if isinstance(cache, ExpandedCache):
            k, v = cache.add(*self.expand(c, k_rope))
        else:
            if cache is not None:
                c, k_rope = cache.add(c, k_rope)
            if not absorb:  # rebuild every head's keys and values, then ordinary attention
                k, v = self.expand(c, k_rope)
        if absorb:  # score against the latents themselves; keys and values are never built
            w_uk, w_uv = self.up().split([self.nope, self.v_dim], dim=1)
            q_latent = torch.einsum("bhtn,hnr->bhtr", q_nope, w_uk)
            scores = (
                q_latent @ c.unsqueeze(1).transpose(-1, -2)
                + q_rope @ k_rope.transpose(-1, -2)
            ) * self.scale
            weights = scores.float().masked_fill(~mask, float("-inf")).softmax(dim=-1)
            mixed = weights.to(c.dtype) @ c.unsqueeze(1)  # b x heads x t x rank
            out = torch.einsum("bhtr,hvr->bhtv", mixed, w_uv)
        else:
            q = torch.cat([q_nope, q_rope], dim=-1)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.scale)
        return self.o_proj(out.transpose(1, 2).reshape(b, t, -1))
```

Проверим, что способы и вправду равносильны. Прогоним один и тот же случайный слой дважды: сначала он восстановит ключи и значения, потом поглотит повышающие проекции (up-projections). Ответ обязан получиться один, и в 32-битных числах так и выходит, с точностью до порядка сложений:

```python
def rope_tables(positions, dim, theta=10000.0, factors=None):
    exponents = torch.arange(0, dim, 2, device=positions.device).float() / dim
    inv_freq = 1.0 / theta**exponents
    if factors is not None:  # MiniCPM3's long-context RoPE stretches each frequency
        inv_freq = inv_freq / torch.tensor(
            factors, device=positions.device, dtype=torch.float
        )
    angles = positions.float()[..., None] * inv_freq
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos()[:, None], angles.sin()[:, None]


small = {
    "hidden_size": 256,
    "num_attention_heads": 8,
    "qk_nope_head_dim": 32,
    "qk_rope_head_dim": 16,
    "v_head_dim": 32,
    "kv_lora_rank": 64,
    "q_lora_rank": 96,
}
torch.manual_seed(0)
layer = MLA(small)
for p in layer.parameters():
    nn.init.normal_(p, std=0.08) if p.dim() > 1 else None
x = torch.randn(2, 40, 256)
cos, sin = rope_tables(torch.arange(40)[None], 16)
causal = torch.ones(40, 40, dtype=torch.bool).tril()
with torch.no_grad():
    rebuilt = layer(x, cos, sin, causal)
    absorbed = layer(x, cos, sin, causal, absorb=True)
print("max difference:", f"{(rebuilt - absorbed).abs().max().item():.2e}")
heads, head = small["num_attention_heads"], small["qk_nope_head_dim"]
per_token = {
    "rebuilt keys and values": heads
    * (head + small["qk_rope_head_dim"] + small["v_head_dim"]),
    "latent and rotary key": small["kv_lora_rank"] + small["qk_rope_head_dim"],
}
print("numbers cached per token per layer:", per_token)
```

<pre class="tfs-printed" markdown="0"><code>max difference: 9.24e-07
numbers cached per token per layer: {&#x27;rebuilt keys and values&#x27;: 640, &#x27;latent and rotary key&#x27;: 80}</code></pre>

Расхождение не больше обычного округления 32-битных чисел, так что поглощение ничего не огрубляет. Арифметика та же, просто проделана в другом порядке, и меняется от этого одно: что приходится хранить.

В нашем игрушечном слое восстановленные ключи и значения занимают в восемь раз больше памяти, чем латент вместе с вращательным ключом. В настоящей модели разрыв ещё шире, потому что на один латент там приходится больше голов и сами они крупнее.

## 3. Зачем позициям отдельные измерения
{: id="3-why-positions-need-their-own-dimensions"}

С вращательными позициями одного $$W^{UK} c_j$$ для ключа токена $$j$$ мало. Его ещё поворачивают, и получается $$R_j W^{UK} c_j$$, где угол поворота $$R_j$$ зависит от $$j$$. Запрос тоже повёрнут, матрицей $$R_t$$. Оценка принимает вид

$$q_t^\top R_t^\top R_j W^{UK} c_j,$$

и между запросом и латентом оказывается матрица, которая зависит сразу от двух позиций. Влить её в запрос раз и навсегда нельзя. В DeepSeek объясняют это так: «Матрица RoPE, связанная с токеном, который генерируется сейчас, окажется между $$W^Q$$ и $$W^{UK}$$, а умножение матриц некоммутативно. Поэтому при инференсе приходится заново вычислять ключи для всех токенов префикса». Выход они нашли такой: из сжатой части вращение убрать совсем и отвести ему несколько собственных измерений. Это и есть *отделённые* (decoupled) вращательные запрос и ключ из слоя, который мы только что написали.

Поломку легко увидеть своими глазами. Сделаем первое, что приходит в голову: повернём ключи, построенные из латентов. А потом как ни в чём не бывало попробуем поглотить проекцию:

```python
torch.manual_seed(1)
t, r, dh = 32, 64, 32
w_uk = torch.randn(dh, r) / math.sqrt(r)
latents = torch.randn(t, r)
query = torch.randn(dh)
cos1, sin1 = rope_tables(torch.arange(t)[None], dh)
keys = rotate((latents @ w_uk.T)[None, None], cos1, sin1)[
    0, 0
]  # rotated after the up-projection
q_rot = rotate(query.expand(1, 1, t, dh), cos1[:, :, -1:], sin1[:, :, -1:])[0, 0, 0]
honest = keys @ q_rot  # the scores the model needs, for the query at the last position
absorbed_scores = latents @ (w_uk.T @ q_rot)  # absorb W_UK as if no rotation sat between
without_rope = latents @ (w_uk.T @ query)
print(
    "scores with rotated keys vs absorbed:  max difference",
    f"{(honest - absorbed_scores).abs().max().item():.2f}",
)
print(
    "the same without RoPE:                  max difference",
    f"{((latents @ w_uk.T) @ query - without_rope).abs().max().item():.2e}",
)
```

<pre class="tfs-printed" markdown="0"><code>scores with rotated keys vs absorbed:  max difference 15.72
the same without RoPE:                  max difference 3.34e-06</code></pre>

Если поглощать проекцию, не глядя на поворот, выйдут оценки, у которых с правильными нет ничего общего. Уберите поворот, и всё снова сходится. Ради этого позиции и отделили. Вращательная часть мала, одна на все головы и лежит в кэше как есть, а большая сжатая часть никогда не вращается, поэтому её и можно поглотить.

## 4. MiniCPM3 на PyTorch
{: id="4-minicpm3-in-pytorch"}

Собственные модели DeepSeek с латентным вниманием на T4 не влезут. Даже DeepSeek-V2-Lite при всей лёгкости имени просит в своей карточке «40GB*1 GPU», то есть одну видеокарту на 40 ГБ, и это в 16-битных числах.

Зато MiniCPM3-4B от OpenBMB приходится впору. Устроена она так же, даже имена параметров взяты у DeepSeek-V2, а размер скромнее: 62 слоя, 40 голов, латент из 256 чисел и вращательный ключ из 32. Веса вышли под лицензией моделей MiniCPM, для исследований бесплатной. Вот конфигурация:

```python
REPO = "openbmb/MiniCPM3-4B"
mini_config = configs["MiniCPM3 4B"]
for key in [
    "hidden_size",
    "num_hidden_layers",
    "num_attention_heads",
    "kv_lora_rank",
    "q_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "intermediate_size",
    "vocab_size",
    "scale_emb",
    "scale_depth",
    "dim_model_base",
]:
    print(f"{key:20} {mini_config.get(key)}")
```

<pre class="tfs-printed" markdown="0"><code>hidden_size          2560
num_hidden_layers    62
num_attention_heads  40
kv_lora_rank         256
q_lora_rank          768
qk_nope_head_dim     64
qk_rope_head_dim     32
intermediate_size    6400
vocab_size           73448
scale_emb            12
scale_depth          1.4
dim_model_base       256</code></pre>

Три последних числа MiniCPM завела себе сама, следуя «тензорным программам» (tensor programs), особому подходу к настройке обучения. Эмбеддинги умножают на `scale_emb`, каждую остаточную ветвь домножают на `scale_depth`, делённое на корень из числа слоёв, а последнее скрытое состояние перед выходным слоем делят на `hidden_size / dim_model_base`.

Вращательные позиции здесь растянуты, причём каждая частота на свой множитель, и все эти множители перечислены в конфигурации под именем `short_factor`. В остальном перед нами знакомый декодер из урока 6, внутрь которого вставлено внимание, написанное выше.

```python
class FeedForward(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, hidden = c["hidden_size"], c["intermediate_size"]
        self.gate_proj = nn.Linear(d, hidden, bias=False)
        self.up_proj = nn.Linear(d, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        eps = c.get("rms_norm_eps", 1e-5)
        self.input_layernorm = RMSNorm(c["hidden_size"], eps)
        self.self_attn = MLA(c)
        self.post_attention_layernorm = RMSNorm(c["hidden_size"], eps)
        self.mlp = FeedForward(c)
        self.residual_scale = c["scale_depth"] / math.sqrt(c["num_hidden_layers"])

    def forward(self, x, cos, sin, mask, cache=None, absorb=False):
        h = self.self_attn(self.input_layernorm(x), cos, sin, mask, cache, absorb)
        x = (
            x + h.float() * self.residual_scale
        )  # the residual stream stays in 32-bit floats
        return x + self.mlp(self.post_attention_layernorm(x)).float() * self.residual_scale


class MiniCPM3(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.embed_tokens = nn.Embedding(c["vocab_size"], c["hidden_size"])
        self.layers = nn.ModuleList([Block(c) for _ in range(c["num_hidden_layers"])])
        self.norm = RMSNorm(c["hidden_size"], c.get("rms_norm_eps", 1e-5))
        self.lm_head = nn.Linear(c["hidden_size"], c["vocab_size"], bias=False)
        scaling = c.get("rope_scaling") or {}
        self.factors = scaling.get("short_factor")
        self.theta = c.get("rope_theta", 10000.0)

    def hidden(self, ids, mask, caches=None, start=0, absorb=False):
        positions = torch.arange(start, start + ids.shape[1], device=ids.device)[None]
        cos, sin = rope_tables(
            positions, self.config["qk_rope_head_dim"], self.theta, self.factors
        )
        x = self.embed_tokens(ids).float() * self.config["scale_emb"]
        for i, layer in enumerate(self.layers):
            cache = caches[i] if caches is not None else None
            x = layer(x, cos, sin, mask, cache, absorb)
        return self.norm(x)

    def logits(self, h):
        c = self.config
        return self.lm_head(h / (c["hidden_size"] / c["dim_model_base"])).float()

    def forward(self, ids, mask, caches=None, start=0, absorb=False):
        return self.logits(self.hidden(ids, mask, caches, start, absorb))


def load_minicpm3(source, c, dtype):
    if Path(source).is_dir():  # the smoke run's small model, saved to disk
        state = load_file(str(next(Path(source).glob("*.safetensors"))))
    else:
        path = hf_hub_download(source, "pytorch_model.bin")
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = {k.removeprefix("model."): v.to(dtype) for k, v in state.items()}
    state.setdefault(
        "lm_head.weight", state["embed_tokens.weight"]
    )  # tied when it isn't stored
    with torch.device("meta"):
        model = MiniCPM3(c)
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device).eval()
```

Сверим нашу модель с моделью Hugging Face на одних и тех же токенах. Эталон, как и в уроке 7, отработает первым и в отдельном процессе, чтобы две копии ни на миг не оказались в памяти вместе.

```python
tok = AutoTokenizer.from_pretrained(REPO)
text = (
    "The Rhine rises in the Swiss Alps, flows through Lake Constance and along "
    "the French–German border, and reaches the North Sea through a delta in the "
    "Netherlands."
)
check_ids = tok(text, return_tensors="pt").input_ids
torch.save(check_ids, WORK_DIR / "check_ids.pt")

if SMOKE:  # a small MiniCPM3 with random weights stands in for the real one
    from transformers import MiniCPM3Config, MiniCPM3ForCausalLM

    small_config = MiniCPM3Config(
        vocab_size=mini_config["vocab_size"],
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        kv_lora_rank=32,
        q_lora_rank=48,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        scale_emb=12,
        scale_depth=1.4,
        dim_model_base=32,
        tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    reference = MiniCPM3ForCausalLM(small_config).eval()
    SOURCE = WORK_DIR / "minicpm3-small"
    reference.save_pretrained(SOURCE)
    with torch.no_grad():
        theirs = reference(check_ids).logits.float()
    mini_config = json.loads((SOURCE / "config.json").read_text())
    mini_config.pop("rope_scaling", None)
else:
    SOURCE = REPO
    script = f"""
import torch
from transformers import AutoConfig, AutoModelForCausalLM
config = AutoConfig.from_pretrained("{REPO}")
# the library's RoPE wants a stretch factor the config omits; 32k of 32k is 1
config.rope_parameters["factor"] = 1.0
model = AutoModelForCausalLM.from_pretrained("{REPO}", config=config, dtype=torch.float16)
model = model.to("cuda").eval()
ids = torch.load("{WORK_DIR / "check_ids.pt"}").to("cuda")
with torch.no_grad():
    torch.save(model(ids).logits.float().cpu(), "{WORK_DIR / "theirs.pt"}")
"""
    subprocess.run([sys.executable, "-c", script], check=True)
    theirs = torch.load(WORK_DIR / "theirs.pt")

model = load_minicpm3(SOURCE, mini_config, HALF)
t = check_ids.shape[1]
causal = torch.ones(t, t, dtype=torch.bool, device=device).tril()
with torch.no_grad():
    ours = model(check_ids.to(device), causal).cpu()
    ours_absorbed = model(check_ids.to(device), causal, absorb=True).cpu()
print("tokens:", t)
print("largest logit:", f"{theirs.abs().max().item():.2f}")
print(
    "max difference, keys and values rebuilt:", f"{(ours - theirs).abs().max().item():.2e}"
)
print("max difference, absorbed:", f"{(ours_absorbed - theirs).abs().max().item():.2e}")
```

<pre class="tfs-printed" markdown="0"><code>tokens: 36
largest logit: 30.34
max difference, keys and values rebuilt: 8.59e-02
max difference, absorbed: 1.07e-01</code></pre>

Оба вида нашей модели совпали с эталоном в пределах округления 16-битных чисел, накопившегося за 62 слоя. Если взять 32-битные числа и маленькую случайную модель, на которой ноутбук проверяют вхолостую, расхождение сожмётся до нескольких миллионных. Веса легли в наши классы без всяких переделок, потому что внимание у MiniCPM3 то же, что у DeepSeek-V2, только числа поменьше.

Текст генерирует цикл из урока 4, у которого теперь в каждом слое свой кэш. Функции `generate` сообщают, какой кэш взять и поглощать ли проекции. Поэтому одни и те же веса могут работать с латентным кэшем и поглощением, как запускает свои модели DeepSeek, а могут и с кэшем восстановленных ключей и значений, как в коде, опубликованном вместе с MiniCPM3.

```python
@torch.no_grad()
def generate(model, ids, steps, cache_kind=LatentCache, absorb=True):
    caches = [cache_kind() for _ in model.layers]
    t = ids.shape[1]
    mask = torch.ones(t, t, dtype=torch.bool, device=device).tril()
    logits = model(ids, mask, caches, absorb=absorb and cache_kind is LatentCache)
    out = [logits[:, -1].argmax(-1)]
    for step in range(steps - 1):
        mask = torch.ones(1, t + step + 1, dtype=torch.bool, device=device)
        logits = model(
            out[-1][:, None],
            mask,
            caches,
            start=t + step,
            absorb=absorb and cache_kind is LatentCache,
        )
        out.append(logits[:, -1].argmax(-1))
    return torch.stack(out, dim=1), caches


messages = [{"role": "user", "content": "Explain in two sentences why the sky is blue."}]
prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(device)
written, caches = generate(model, ids, 12 if SMOKE else 80)
print(tok.decode(written[0], skip_special_tokens=True))
cached = sum(c.bytes() for c in caches)
print(f"cache: {cached / 1024:.0f} KiB for {ids.shape[1] + written.shape[1] - 1} tokens")
```

<pre class="tfs-printed" markdown="0"><code>The sky appears blue because the Earth&#x27;s atmosphere scatters sunlight in all directions. Blue light is scattered more than other colors because it travels as shorter, smaller waves.
cache: 3453 KiB for 99 tokens</code></pre>

## 5. Сколько помещается на T4
{: id="5-the-budget-on-a-t4"}

Таблицу из раздела 1 дала чистая арифметика, пора проверить её на железе. Пусть MiniCPM3 читает длинный документ кусками по тысяче токенов, сначала с одним кэшем, потом с другим, пока у видеокарты не кончится память.

Каждый кусок обращает внимание на всё, что было до него. При латентном кэше ключи и значения слоя восстанавливают ради одного этого куска и тут же выбрасывают, а хранить остаются только латенты.

```python
def long_document(n_tokens):
    name = "wikitext-103-raw-v1/test-00000-of-00001.parquet"
    path = hf_hub_download("Salesforce/wikitext", name, repo_type="dataset")
    ids = tok("".join(pd.read_parquet(path)["text"].tolist())[: n_tokens * 8]).input_ids[
        :n_tokens
    ]
    return torch.tensor(ids)[None]


CHUNK = 64 if SMOKE else 1024
LIMIT = 512 if SMOKE else 32768
document = long_document(LIMIT).to(device)


@torch.no_grad()
def read_until_full(cache_kind):
    caches = [cache_kind() for _ in model.layers]
    reached, kept = 0, []
    torch.cuda.empty_cache() if device == "cuda" else None
    try:
        for start in range(0, document.shape[1], CHUNK):
            chunk = document[:, start : start + CHUNK]
            n = chunk.shape[1]
            mask = torch.ones(n, start + n, dtype=torch.bool, device=device).tril(
                diagonal=start
            )
            model.hidden(chunk, mask, caches, start=start)
            reached = start + n
            kept.append((reached, sum(c.bytes() for c in caches)))
    except torch.cuda.OutOfMemoryError:
        pass
    del caches
    torch.cuda.empty_cache() if device == "cuda" else None
    return reached, kept


capacity = {}
for name, kind in [
    ("latent cache", LatentCache),
    ("rebuilt keys and values", ExpandedCache),
]:
    reached, kept = read_until_full(kind)
    capacity[name] = kept
    print(
        f"{name:26} read {reached:6,} tokens before running out"
        if reached < LIMIT
        else f"{name:26} read all {reached:,} tokens"
    )

fig, ax = plt.subplots(figsize=(7.4, 3.6))
for (name, kept), color in zip(capacity.items(), [COLORS["enc"], COLORS["dec"]]):
    ax.plot(
        [k for k, _ in kept],
        [b / 1e9 for _, b in kept],
        color=color,
        label=name,
        linewidth=2,
    )
ax.set_xlabel("tokens read")
ax.set_ylabel("cache, GB")
ax.set_title("MiniCPM3-4B on one T4, one document read in chunks")
ax.legend(frameon=False)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>latent cache               read all 32,768 tokens
rebuilt keys and values    read  7,168 tokens before running out</code></pre>

<img class="tfs-output" src="/assets/posts/arch/08/ru/output-01.png" alt="С латентным кэшем модель дочитала документ до конца, а с кэшем восстановленных ключей и значений осилила лишь начало. Слева направо растёт число токенов, прочитанных MiniCPM3-4B на одной T4, снизу вверх размер кэша в гигабайтах. Кэш восстановленных ключей и значений круто взмывает почти до шести гигабайт и обрывается вскоре после семи тысяч токенов, латентный полого поднимается и к концу документа чуть превышает один гигабайт" loading="lazy">

С латентным кэшем модель прочла все 32 768 токенов, и занял он около гигабайта. С кэшем восстановленных ключей и значений память кончилась, едва позади осталась пятая часть документа.

Модель та же, веса те же, разница только в том, что мы решили хранить. И второй кэш не выдуман нарочно, чтобы было кого побеждать: восстановленные ключи и значения держат в памяти и код, опубликованный вместе с MiniCPM3, и её реализация в vLLM.

Но память — только половина счёта, есть ещё и время. С латентным кэшем каждый новый токен либо восстанавливает в каждом слое ключи и значения всего контекста, либо поглощает проекции и работает в латентном пространстве, где голова считает скалярное произведение по 256 + 32 числам латента вместо 64 + 32 чисел ключа.

Засечём время одного шага генерации при разной длине контекста и сравним три способа.

```python
@torch.no_grad()
def step_time(context, cache_kind, absorb, repeats=5):
    """Median time of one new token after `context` tokens; NaN if the cache doesn't fit."""
    caches = [cache_kind() for _ in model.layers]
    try:
        for start in range(0, context, CHUNK):
            chunk = document[:, start : min(start + CHUNK, context)]
            n = chunk.shape[1]
            mask = torch.ones(n, start + n, dtype=torch.bool, device=device).tril(
                diagonal=start
            )
            model.hidden(chunk, mask, caches, start=start)
        token = document[:, context : context + 1]
        mask = torch.ones(1, context + 1, dtype=torch.bool, device=device)
        timings = []
        for _ in range(repeats):
            if device == "cuda":
                torch.cuda.synchronize()
            begin = time.time()
            model.hidden(token, mask, caches, start=context, absorb=absorb)
            if device == "cuda":
                torch.cuda.synchronize()
            timings.append(time.time() - begin)
            for (
                cache
            ) in caches:  # take the step back out, so every repeat sees the same context
                if isinstance(cache, LatentCache):
                    cache.c, cache.k_rope = cache.c[:, :-1], cache.k_rope[:, :, :-1]
                else:
                    cache.k, cache.v = cache.k[:, :, :-1], cache.v[:, :, :-1]
        return float(np.median(timings))
    except torch.cuda.OutOfMemoryError:
        return float("nan")
    finally:
        del caches
        if device == "cuda":
            torch.cuda.empty_cache()


contexts = [128, 256] if SMOKE else [1024, 2048, 4096, 8192]
ways = [
    ("latent cache, rebuilt each step", LatentCache, False),
    ("latent cache, absorbed", LatentCache, True),
    ("rebuilt keys and values cached", ExpandedCache, False),
]
speed = []
for context in contexts:
    for name, kind, absorb in ways:
        speed.append(
            {
                "context": context,
                "way": name,
                "ms per token": 1000 * step_time(context, kind, absorb),
            }
        )
speed = pd.DataFrame(speed)
table(
    speed.pivot(index="way", columns="context", values="ms per token").reset_index(),
    digits=1,
)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">way</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">1024</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">2048</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">4096</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">8192</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">latent cache, absorbed</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">120.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">120.4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">117.4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128.5</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">latent cache, rebuilt each step</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">106.7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">104.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">142.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">261.8</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">rebuilt keys and values cached</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">104.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">99.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">125.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">nan</td></tr></tbody></table></div>

Ведут они себя совсем по-разному. С поглощением (`absorbed`) новый токен стоит здесь почти одинаково при любой длине контекста. Время уходит на остальную модель, ведь нужно прочесть 8 ГБ весов и пройти 62 слоя, и на таком фоне оценки для нескольких тысяч латентов обходятся в сущие гроши.

Если же восстанавливать ключи и значения на каждом шаге (`rebuilt each step`), то с ростом контекста шаг дорожает и дорожает: заново вычисляется всё прочитанное, и так каждый раз. Кэш восстановленных ключей и значений (`cached`) быстрее всех на коротком контексте, потому что внимание тогда самое обычное. Но на 8192 токена памяти под него уже не хватает, и вместо времени в таблице стоит `nan`.

У поглощения тоже есть своя цена. На каждый токен в кэше голова считает оценку по 256 + 32 числам вместо 64 + 32 и смешивает по 256 чисел вместо 64, так что арифметики во внимании набирается в несколько раз больше.

На большой видеокарте, когда голов много, эта арифметика и съедает время. В заметках DeepSeek о ядрах (kernels), то есть о программах для видеокарты, сказано: «Ядро MLA упирается в вычисления, хотя работает на этапе декодирования» (обычно на этом этапе всё упирается в память).

Поэтому движки, которые обслуживают модели, применяют каждый вид там, где он уместнее. Документация vLLM описывает восстановление для чтения промпта, а поглощение для генерации. Первое, по её словам, щадит вычисления (compute friendly), второе щадит пересылку данных (data-movement friendly).

## 6. Можно ли переделать готовую модель
{: id="6-a-latent-cache-for-a-model-that-wasnt-trained-with-one"}

Если латентное внимание так хорошо, почему бы не приделать его к моделям, которые обучались без него? Желающие нашлись.

Авторы MHA2MLA раскладывают веса ключей и значений на общие множители с помощью SVD (сингулярного разложения), а потом дообучают модель на «0,6–1 %» данных<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Ji, T., Guo, B., Wu, Y., et al. (2025). Towards economical inference: enabling DeepSeek&#x27;s multi-head latent attention in any Transformer-based LLMs. arXiv:2502.14837.">2</a>]</sup>. Авторы TransMLA вместо весов берут ключи и значения, которые модель выдаёт на самом деле, применяют к ним метод главных компонент (PCA) и сообщают, что безо всякого обучения «сжали KV-кэш LLaMA-2 на 68,75 %, а качество просело всего на 1,65 %»<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Meng, F., Tang, P., Yao, Z., et al. (2025). TransMLA: multi-head latent attention is all you need. arXiv:2502.07864.">3</a>]</sup>.

Самый простой вариант испытаем на Qwen3-0.6B из урока 6. В каждом слое ключи (до нормализации и поворота) и значения получаются из двух матриц, вместе это 2048 чисел на токен. Поставим на место этих матриц две другие: понижающую проекцию до $$r$$ чисел, то есть до латента, который мы хранили бы в кэше, и повышающую проекцию обратно:

$$\begin{bmatrix} k \\ v \end{bmatrix} = W x \;\approx\; B\,(A x),$$

$$A \in \mathbb{R}^{r \times d}, \qquad B \in \mathbb{R}^{2048 \times r}.$$

Выбрать $$A$$ и $$B$$ можно двояко. *SVD весов* ищет наилучшее приближение ранга $$r$$ для самой матрицы $$W$$. *PCA активаций* смотрит на несколько тысяч токенов настоящего текста, находит $$r$$ направлений, вдоль которых ключи и значения меняются сильнее всего, и проецирует на них.

Первый способ текста не видел и считает все направления входа равновероятными. Второй знает, какие входы попадаются модели на самом деле. Будем уменьшать $$r$$ и следить за потерей на отложенном тексте.

Поворот по-прежнему приходится делать после повышающей проекции, поэтому хранить латент такая модель может, а поглощать проекции нет. Но нас пока занимает вопрос попроще: насколько ключи и значения вообще поддаются сжатию.

```python
QWEN = "Qwen/Qwen3-0.6B"
del model
torch.cuda.empty_cache() if device == "cuda" else None
qwen_tok = AutoTokenizer.from_pretrained(QWEN)
if SMOKE:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    qwen = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=qwen_tok.vocab_size + 300,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
        )
    )
    qwen = qwen.to(device).eval()
else:
    qwen = AutoModelForCausalLM.from_pretrained(QWEN, dtype=HALF).to(device).eval()

name = "wikitext-103-raw-v1/test-00000-of-00001.parquet"
path = hf_hub_download("Salesforce/wikitext", name, repo_type="dataset")
wiki = "".join(pd.read_parquet(path)["text"].tolist())
qwen_ids = qwen_tok(wiki[: 400_000 if not SMOKE else 20_000]).input_ids
SEQ = 64 if SMOKE else 512
n_windows = len(qwen_ids) // SEQ
windows = torch.tensor(qwen_ids[: n_windows * SEQ]).view(n_windows, SEQ)
calibration, held_out = (
    windows[: n_windows // 2],
    windows[n_windows // 2 :][: 4 if SMOKE else 32],
)


def loss_on(batches, batch=8):
    total, count = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(batches), batch):
            ids = batches[i : i + batch].to(device)
            logits = qwen(ids).logits.float()
            total += F.cross_entropy(
                logits[:, :-1].flatten(0, 1), ids[:, 1:].flatten(), reduction="sum"
            ).item()
            count += ids[:, 1:].numel()
    return total / count


attention = [layer.self_attn for layer in qwen.model.layers]
modules = [
    (a.k_proj, a.v_proj) for a in attention
]  # the original projections, put back after each test
original = [(k.weight.detach(), v.weight.detach()) for k, v in modules]
kv_width = original[0][0].shape[0] + original[0][1].shape[0]

# the keys (before norm and rotation) and values of real text, for the PCA
inputs = [[] for _ in attention]
hooks = [
    a.k_proj.register_forward_hook(
        lambda m, i, o, k=k: inputs[k].append(i[0].detach().float().flatten(0, 1).cpu())
    )
    for k, a in enumerate(attention)
]
with torch.no_grad():
    for i in range(0, min(len(calibration), 4 if SMOKE else 16), 4):
        qwen(calibration[i : i + 4].to(device))
for hook in hooks:
    hook.remove()


class LowRank(nn.Module):
    """y = B (A x): the projection goes through r numbers."""

    def __init__(self, a, b):
        super().__init__()
        self.a, self.b = nn.Parameter(a), nn.Parameter(b)

    def forward(self, x):
        return (x @ self.a.T) @ self.b.T


def compress(rank, method):
    for k, a in enumerate(attention):
        w = torch.cat(original[k]).float()  # (2048 x d): keys, then values
        if method == "weight SVD":
            u, s, vt = torch.linalg.svd(w, full_matrices=False)
            down, up = s[:rank, None] * vt[:rank], u[:, :rank]
        else:
            x = torch.cat(inputs[k]).to(w.device)
            y = x @ w.T  # the keys and values this layer produced
            directions = torch.linalg.eigh(y.T @ y / len(y)).eigenvectors[:, -rank:]
            down, up = directions.T @ w, directions
        n_k = original[k][0].shape[0]
        dtype = original[k][0].dtype
        a.k_proj = LowRank(down.to(dtype), up[:n_k].to(dtype))
        a.v_proj = LowRank(down.to(dtype), up[n_k:].to(dtype))


def restore():
    for a, (k_proj, v_proj) in zip(attention, modules):
        a.k_proj, a.v_proj = k_proj, v_proj


base_loss = loss_on(held_out)
ranks = [kv_width // 2, kv_width // 4, kv_width // 8, kv_width // 16, kv_width // 32]
conversion = [
    {"method": m, "latent": kv_width, "loss": base_loss}
    for m in ["weight SVD", "activation PCA"]
]
for method in ["weight SVD", "activation PCA"]:
    for rank in ranks:
        compress(rank, method)
        conversion.append({"method": method, "latent": rank, "loss": loss_on(held_out)})
restore()
conversion = pd.DataFrame(conversion)
fig, ax = plt.subplots(figsize=(7.2, 3.6))
for (method, chunk), color in zip(
    conversion.groupby("method"), [COLORS["att"], COLORS["dec"]]
):
    chunk = chunk.sort_values("latent")
    ax.plot(chunk["latent"], chunk["loss"], marker="o", color=color, label=method)
ax.axhline(base_loss, color=COLORS["line"], linestyle="--", linewidth=1)
ax.set_xscale("log", base=2)
ax.set_xticks([kv_width] + ranks, [str(r) for r in [kv_width] + ranks])
ax.set_xlabel(f"numbers cached per token per layer (keys and values: {kv_width})")
ax.set_ylabel("loss on held-out text")
ax.set_title("Qwen3-0.6B with its keys and values squeezed through a latent, no training")
ax.legend(frameon=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/08/ru/output-02.png" alt="Вдвое ужать ключи и значения Qwen3-0.6B удаётся даром, а дальше потеря растёт, и с SVD весов намного быстрее. Слева направо растёт количество чисел, которое слой хранит на токен, снизу вверх потеря на отложенном тексте, пунктиром показана потеря нетронутой модели. При 2048 и 1024 числах оба способа ничего не теряют. При 512 потеря с PCA активаций подходит к четырём, с SVD весов переваливает за восемь, а при 64 первая доходит до восьми с небольшим, вторая превышает шестнадцать" loading="lazy">

При 1024 числах ни один из способов ничего не теряет, и это первое, чему учит наш опыт. Скрытое состояние Qwen3-0.6B само состоит всего из 1024 чисел, а ключи и значения, все 2048, вычислены из него линейно, и сведений в них не больше, чем в нём самом. Выходит, модель хранит вдвое больше, чем ей нужно.

Ниже этой черты дороги расходятся. SVD весов быстро разваливается, PCA активаций сдаёт постепенно, оттого авторы TransMLA и работают с ключами и значениями, которые модель выдаёт на самом деле. Но и с PCA потеря при четверти исходного кэша уже заметно выше прежней, а дальше только растёт.

Стало быть, переделать модель можно, но не даром. Авторы всех опубликованных переделок потом всё же дообучают модель, в MHA2MLA на данных, объём которых составляет доли процента от предобучения. К тому же сначала надо отделить вращательные позиции, а за это мы в своём опыте и не брались.

## 7. Меньше битов на число
{: id="7-fewer-bits-per-number"}

Зато покороче записывать числа можно в любой модели. Авторы KIVI обнаружили, что ключи и значения требуют разного обращения: «Кэш ключей следует квантовать по каналам […] Кэш значений, напротив, следует квантовать по токенам», потому что «в кэше ключей в некоторых каналах, всегда одних и тех же, стоят очень большие числа, а в кэше значений заметной закономерности у выбросов нет»<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Liu, Z., Yuan, J., Jin, H., et al. (2024). KIVI: a tuning-free asymmetric 2bit quantization for KV cache. ICML 2024.">4</a>]</sup>.

Испытаем обе группировки на ключах и значениях Qwen3 при 8, 4 и 2 битах: будем округлять числа по дороге в кэш и измерять потерю. В таблице `per channel` означает «по каналам», а `per token` «по токенам».

```python
def fake_quantize(x, bits, dim):
    """Round x to 2**bits levels per slice along `dim`, then back to floats."""
    low, high = x.amin(dim=dim, keepdim=True), x.amax(dim=dim, keepdim=True)
    step = (high - low).clamp(min=1e-8) / (2**bits - 1)
    return ((x - low) / step).round() * step + low


class Quantized(nn.Module):
    def __init__(self, inner, bits, dim):
        super().__init__()
        self.inner, self.bits, self.dim = inner, bits, dim

    def forward(self, x):
        return fake_quantize(self.inner(x), self.bits, self.dim)


def quantize_cache(bits, keys_by, values_by):
    by = {"channel": 1, "token": 2}  # outputs are batch x tokens x channels
    for a, (k_proj, v_proj) in zip(attention, modules):
        a.k_proj = Quantized(k_proj, bits, by[keys_by])
        a.v_proj = Quantized(v_proj, bits, by[values_by])


quantization = [{"bits": 16, "grouping": "none", "loss": base_loss}]
for bits in [8, 4, 2]:
    for keys_by, values_by in [("channel", "token"), ("token", "token")]:
        quantize_cache(bits, keys_by, values_by)
        quantization.append(
            {
                "bits": bits,
                "grouping": f"keys per {keys_by}, values per {values_by}",
                "loss": loss_on(held_out),
            }
        )
restore()
table(pd.DataFrame(quantization), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">bits</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">grouping</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">loss</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">none</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.403</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">keys per channel, values per token</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.403</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">keys per token, values per token</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.404</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">keys per channel, values per token</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.554</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">keys per token, values per token</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.687</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">keys per channel, values per token</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10.709</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">keys per token, values per token</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13.827</td></tr></tbody></table></div>

Восемь битов не стоят ничего, что удалось бы измерить. Поэтому 8-битный кэш, из целых чисел или из чисел FP8, включается в движках простым переключателем.

На четырёх битах уже важно, как группировать. Если округлять ключи по каналам, потеря остаётся заметно ближе к исходной, чем при округлении по токенам, как и предсказывает KIVI: в нескольких каналах ключей числа намного больше, чем в остальных.

На двух битах у нас рушатся оба варианта. KIVI до двух битов добирается, но и действует осторожнее нашего наброска: ключи округляет небольшими группами токенов, а не по всему тексту сразу, и самые свежие токены хранит с полной точностью.

К тому же наше округление по каналам видит сразу всю последовательность. Кэшу, который заполняется по одному токену, заглянуть вперёд не дано.

## 8. Чем платить за экономию
{: id="8-where-each-lever-fits"}

За каждый приём из этого урока чем-нибудь да платишь, зато их можно складывать.

Группы запросов из урока 6 теперь приняты по умолчанию и есть почти в каждой новой модели, а стоят чуть-чуть качества и ничего сверх того. Локальные слои, тоже из урока 6, урезают кэш большинства слоёв до размеров окна, но модель нужно сразу так и обучать.

Латентное внимание режет ещё глубже: при тех же размерах от кэша остаётся около четверти того, что хранили бы восемь групп запросов. Расплачиваться приходится лишней арифметикой на каждом новом токене, и модель опять же нужно либо обучать с ним с самого начала, либо переделывать и дообучать.

Без нового обучения обходятся короткие числа и толковое управление памятью. 8-битный кэш, как мы видели, вдвое сокращает память даром, а с форматами ещё короче нужна осторожность.

Управление памятью важнее, чем кажется. До появления vLLM, по измерениям её авторов, в существующих системах «лишь 20,4–38,2 % памяти KV-кэша занято настоящими состояниями токенов»<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Kwon, W., Li, Z., Zhuang, S., et al. (2023). Efficient memory management for large language model serving with PagedAttention. SOSP 2023.">5</a>]</sup>. Остальное пропадало впустую, потому что место бронировали с запасом, под самый длинный возможный ответ.

PagedAttention режет кэш на одинаковые блоки, похожие на страницы памяти в операционной системе, и запросы с общим началом пользуются общими блоками. Это то самое кэширование префикса из урока 6, только теперь о нём заботится сервер.

В промышленности всё это складывают вместе. Character.AI, по её собственному рассказу, сократила кэш «более чем в 20 раз»: у неё внимание со многими запросами, один глобальный слой из шести, общие ключи и значения у соседних слоёв и 8-битные числа. «Мы применяем квантование int8 к весам модели, активациям и KV-кэшу внимания»<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Character.AI, 2024. web.archive.org.">6</a>]</sup>.

Общие ключи и значения для нескольких слоёв выросли в отдельное направление исследований, от межслойного внимания (cross-layer attention)<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Brandon, W., Mishra, M., Nrusimha, A., et al. (2024). Reducing Transformer key-value cache size with cross-layer attention. arXiv:2405.12981.">7</a>]</sup> до YOCO, где один кэш служит всей модели<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Sun, Y., Dong, L., Zhu, Y., et al. (2024). You only cache once: decoder-decoder architectures for language models. NeurIPS 2024.">8</a>]</sup>. А когда других средств не осталось, модель можно заставить забывать. H2O хранит те немногие токены, которые собирают большую часть внимания, и выбрасывает остальные<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Источник 9: Zhang, Z., Sheng, Y., Zhou, T., et al. (2023). H2O: heavy-hitter oracle for efficient generative inference of large language models. NeurIPS 2023.">9</a>]</sup>.

Что из этого следует для T4, видно по таблице из раздела 1, если вычесть из памяти веса. Рядом с моделью на 4 миллиарда параметров в 16-битных числах уместится горстка длинных разговоров, если кэш у неё с группами запросов. С латентным кэшем их поместится в несколько раз больше, а с 8-битными числами ещё вдвое больше.

Осталось выписать паспорт DeepSeek-V2, модели, с которой началось латентное внимание, и отметить на семейном древе ветвь этого урока:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/08/ru/passport-light.png" width="760" alt="Паспорт DeepSeek-V2, первой модели с латентным вниманием. Опубликована в мае 2024 года, DeepSeek-AI, веса открыты. Декодер со смесью экспертов, 236 млрд параметров, 21 млрд работают на одном токене, 160 выбираемых экспертов, из которых на токен берут 6, и 2 общих. Предобучение: 8,1 трлн токенов. Внимание многоголовое латентное, 128 голов, на токен и слой латент из 512 чисел и вращательный ключ из 64, запросы сжаты до 1536. Позиции: отделённые вращательные измерения, по 64 на голову. Кэш: 576 чисел на токен в каждом слое, столько же, сколько хранили бы 2,25 группы запросов. Словарь: 102 400 токенов. Хороша для длинных разговоров сразу со многими пользователями. Не годится для одной видеокарты" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/08/ru/passport-dark.png" width="760" alt="Паспорт DeepSeek-V2, первой модели с латентным вниманием. Опубликована в мае 2024 года, DeepSeek-AI, веса открыты. Декодер со смесью экспертов, 236 млрд параметров, 21 млрд работают на одном токене, 160 выбираемых экспертов, из которых на токен берут 6, и 2 общих. Предобучение: 8,1 трлн токенов. Внимание многоголовое латентное, 128 голов, на токен и слой латент из 512 чисел и вращательный ключ из 64, запросы сжаты до 1536. Позиции: отделённые вращательные измерения, по 64 на голову. Кэш: 576 чисел на токен в каждом слое, столько же, сколько хранили бы 2,25 группы запросов. Словарь: 102 400 токенов. Хороша для длинных разговоров сразу со многими пользователями. Не годится для одной видеокарты" loading="lazy">

<img class="tfs-figure tfs-light" src="/assets/posts/arch/08/ru/family-light.png" width="760" alt="На семейном древе выделены KV-кэш и MLA, восьмой урок курса. Семь первых уроков, от BERT до смеси экспертов, уже пройдены, впереди длинный контекст, Mamba и гибриды, Whisper и модели не только для текста" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/08/ru/family-dark.png" width="760" alt="На семейном древе выделены KV-кэш и MLA, восьмой урок курса. Семь первых уроков, от BERT до смеси экспертов, уже пройдены, впереди длинный контекст, Mamba и гибриды, Whisper и модели не только для текста" loading="lazy">

## Источники
{: id="references"}

1. {:#ref-1} DeepSeek-AI (2024). [DeepSeek-V2: a strong, economical, and efficient mixture-of-experts language model](https://arxiv.org/abs/2405.04434). arXiv:2405.04434. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Ji, T., Guo, B., Wu, Y., et al. (2025). [Towards economical inference: enabling DeepSeek's multi-head latent attention in any Transformer-based LLMs](https://arxiv.org/abs/2502.14837). arXiv:2502.14837. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Meng, F., Tang, P., Yao, Z., et al. (2025). [TransMLA: multi-head latent attention is all you need](https://arxiv.org/abs/2502.07864). arXiv:2502.07864. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Liu, Z., Yuan, J., Jin, H., et al. (2024). [KIVI: a tuning-free asymmetric 2bit quantization for KV cache](https://arxiv.org/abs/2402.02750). *ICML 2024*. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Kwon, W., Li, Z., Zhuang, S., et al. (2023). [Efficient memory management for large language model serving with PagedAttention](https://arxiv.org/abs/2309.06180). *SOSP 2023*. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Character.AI, 2024. [web.archive.org](https://web.archive.org/web/20240620140946/https://research.character.ai/optimizing-inference/). <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Brandon, W., Mishra, M., Nrusimha, A., et al. (2024). [Reducing Transformer key-value cache size with cross-layer attention](https://arxiv.org/abs/2405.12981). arXiv:2405.12981. <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Sun, Y., Dong, L., Zhu, Y., et al. (2024). [You only cache once: decoder-decoder architectures for language models](https://arxiv.org/abs/2405.05254). *NeurIPS 2024*. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Zhang, Z., Sheng, Y., Zhou, T., et al. (2023). [H2O: heavy-hitter oracle for efficient generative inference of large language models](https://arxiv.org/abs/2306.14048). *NeurIPS 2023*. <a class="ref-back" href="#cite-9" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} DeepSeek-AI (2024). [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437). arXiv:2412.19437.
11. {:#ref-11} Kimi Team (2025). [Kimi K2: open agentic intelligence](https://arxiv.org/abs/2507.20534). arXiv:2507.20534.
12. {:#ref-12} Shazeer, N. (2019). [Fast Transformer decoding: one write-head is all you need](https://arxiv.org/abs/1911.02150). arXiv:1911.02150.
13. {:#ref-13} Ainslie, J., Lee-Thorp, J., de Jong, M., et al. (2023). [GQA: training generalized multi-query Transformer models from multi-head checkpoints](https://arxiv.org/abs/2305.13245). *EMNLP 2023*.
14. {:#ref-14} Hooper, C., Kim, S., Mohammadzadeh, H., et al. (2024). [KVQuant: towards 10 million context length LLM inference with KV cache quantization](https://arxiv.org/abs/2401.18079). *NeurIPS 2024*.
15. {:#ref-15} OpenBMB (2024). [MiniCPM3-4B](https://huggingface.co/openbmb/MiniCPM3-4B), карточка модели и веса по лицензии моделей MiniCPM.
{: .tfs-refs}

{% endraw %}
