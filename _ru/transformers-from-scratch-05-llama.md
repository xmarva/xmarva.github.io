---
layout: post
lang: ru
permalink: /ru/blog/2026/transformers-from-scratch-05-llama/
title: "Что Llama изменила в трансформере"
date: 2025-09-01 14:00:00
last_updated: 2026-11-02
description: "Pre-norm, RMSNorm, SwiGLU и RoPE на PyTorch. Вносим их в переводчик по одному и смотрим, больше ли от них пользы, чем от простой смены случайного зерна"
tags: [transformers-from-scratch, llama, rope, transformer, pytorch]
categories: machine-learning
thumbnail: /assets/posts/tfs/05/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/tfs/05/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Трансформеры с нуля до продакшена</strong> · урок 5 из 10 · <a href="/teaching/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformers-from-scratch-05-what-llama-changed">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformers-from-scratch/blob/main/notebooks/colab/05_llama.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformers-from-scratch">код на GitHub</a></p>

У старшей Llama 3.1, открытой модели Meta, 405 миллиардов параметров. А чертёж у неё тот же, по которому вы на втором уроке собрали свою модель: трансформер 2017 года, где заменили всего несколько деталей.

Чтобы узнать, какие именно, скачивать шестнадцать гигабайт весов не придётся. Всё написано в файле конфигурации и в заголовках файлов с весами:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/05/ru/hero-light.png" width="760" alt="Llama 3.1 8B намного больше нашего трансформера, а в устройстве отличается всего пятью деталями. У каждой группы голов общие ключи и значения, RMSNorm стоит перед подслоем вместо LayerNorm после него, SwiGLU сменил ReLU, вращение позиций сменило прибавленные синусоиды, а смещений нет совсем" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/05/ru/hero-dark.png" width="760" alt="Llama 3.1 8B намного больше нашего трансформера, а в устройстве отличается всего пятью деталями. У каждой группы голов общие ключи и значения, RMSNorm стоит перед подслоем вместо LayerNorm после него, SwiGLU сменил ReLU, вращение позиций сменило прибавленные синусоиды, а смещений нет совсем" loading="lazy">

По размеру две модели различаются в восемьсот с лишним раз, и удивляться тут нечему. Об остальном в статье Meta сказано прямо: у Llama 3 «стандартная плотная архитектура трансформера», а успехами она обязана «прежде всего более качественным и разнообразным данным и возросшему масштабу обучения» <sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Llama Team, AI @ Meta (2024). The Llama 3 Herd of Models.">1</a>]</sup>.

Интереснее пять выделенных строк. За каждой стоит находка, пережившая годы, когда трансформер не улучшал только ленивый. Толк из этого выходил редко: когда исследователи из Google заново написали десятки опубликованных улучшений поверх одного и того же кода, большинство не дало почти ничего<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Narang, S. et al. (2021). Do Transformer Modifications Transfer Across Implementations and Applications?. EMNLP.">2</a>]</sup>.

Поэтому верить Llama на слово мы не станем. Внесём её решения в собственный переводчик по одному, обучим каждую версию с одинаковым бюджетом, а рассудят их метрики и бутстрэп из четвёртого урока.

То, что идёт на пользу чат-боту с 7 миллиардами параметров, вовсе не обязано помогать переводчику с десятью миллионами. Узнать, помогает ли, можно одним способом: измерить.

**Что мы сделаем**

1. Прочтём конфигурацию Llama 3.1 и размеры её матриц, не скачивая самих весов.
2. Ускорим обучение слитным вниманием (fused attention), с которого начинается любая современная реализация.
3. Напишем нормализацию перед подслоем (pre-norm), RMSNorm, SwiGLU и вращательные позиции (RoPE) и сверим каждую деталь с эталоном.
4. Поднимемся по лестнице абляций, то есть обучим пять моделей, каждая из которых отличается от предыдущей одним изменением. А потом сменим случайное зерно (seed), от которого зависят начальные веса и порядок батчей, и посмотрим, много ли останется от наших выводов.
5. Добавим KV-кэш, обучим итоговую модель по полному рецепту третьего урока, сравним её с тогдашней и опубликуем.

**Что понадобится**: видеокарта. В Kaggle её включают в меню *Settings → Accelerator → GPU*, а в Colab в меню *Runtime → Change runtime type → T4 GPU*.

Ноутбук сам скачает данные и токенизатор первого урока, модель третьего, чекпойнт COMET из четвёртого и результаты запусков с другими зёрнами, а потом обучит десять моделей, большинство из них наскоро. На T4 всё вместе занимает примерно час с четвертью.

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
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, get_safetensors_metadata, hf_hub_download
from safetensors.torch import load_file, save_file
from tfs import decoding, training
from tfs.comet import Comet
from tfs.model import Transformer, positional_encoding
from tokenizers import Tokenizer

# sacreBLEU, the reference implementation of BLEU and chrF
if importlib.util.find_spec("sacrebleu") is None:
    pip = [sys.executable, "-m", "pip", "install", "-q"]
    subprocess.check_call(pip + ["sacrebleu==2.6.0"])
import sacrebleu

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you train in full
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda" or SMOKE, "This lesson trains ten models: switch to a GPU."
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Что внутри Llama 3.1
{: id="1-inside-llama-31"}

В репозиторий самой Meta на Hugging Face Hub пускают только тех, кто принял лицензию. Файлы ниже взяты из точной копии, где этого не требуют, а прочесть нам нужно одну лишь конфигурацию, несколько килобайт:

```python
LLAMA = "unsloth/Meta-Llama-3.1-8B-Instruct"  # Meta's Llama 3.1 8B, no license gate
with open(hf_hub_download(LLAMA, "config.json")) as f:
    llama = json.load(f)

FIELDS = ["num_hidden_layers", "hidden_size", "num_attention_heads", "num_key_value_heads",
          "intermediate_size", "hidden_act", "rms_norm_eps", "rope_theta", "vocab_size"]
table(pd.DataFrame({"setting": FIELDS, "value": [str(llama[name]) for name in FIELDS]}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">setting</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">value</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">num_hidden_layers</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">32</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">hidden_size</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">4096</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">num_attention_heads</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">32</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">num_key_value_heads</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">intermediate_size</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">14336</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">hidden_act</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">silu</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">rms_norm_eps</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1e-05</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">rope_theta</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">500000.0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vocab_size</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">128256</td></tr></tbody></table></div>

Веса хранятся в файлах **safetensors**, как и наши начиная с третьего урока. Каждый такой файл открывается заголовком, где перечислены все тензоры с именами, размерами и типами, и Hub готов отдать один только заголовок.

Поэтому, чтобы узнать форму любой матрицы весов, хватает нескольких запросов. Вот первый из 32 слоёв Llama:

```python
metadata = get_safetensors_metadata(LLAMA)
rows, total, biases = [], 0, []
for file_metadata in metadata.files_metadata.values():
    for name, tensor in file_metadata.tensors.items():
        total += math.prod(tensor.shape)
        if name.endswith("bias"):
            biases.append(name)
        if ".layers.0." in name:
            short = name.removeprefix("model.layers.0.")
            rows.append({"tensor": short, "shape": str(tensor.shape)})
print(f"parameters, counted from the headers: {total / 1e9:.2f} billion")
print("bias tensors:", len(biases))
table(pd.DataFrame(rows))
```

<pre class="tfs-printed" markdown="0"><code>parameters, counted from the headers: 8.03 billion
bias tensors: 0</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">tensor</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">shape</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">input_layernorm.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[4096]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">mlp.down_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[4096, 14336]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">mlp.gate_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[14336, 4096]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">mlp.up_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[14336, 4096]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">post_attention_layernorm.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[4096]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">self_attn.k_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[1024, 4096]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">self_attn.o_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[4096, 4096]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">self_attn.q_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[4096, 4096]</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">self_attn.v_proj.weight</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">[1024, 4096]</td></tr></tbody></table></div>

Эти размеры читаются как технический паспорт. Проекция запросов — 4096 × 4096, то есть 32 головы по 128 чисел.

Проекции ключей и значений куда уже, всего 1024, то есть 8 голов по 128. На каждые четыре головы запросов приходится одна голова ключей и одна голова значений. Такое устройство называется **вниманием с группами запросов** (grouped-query attention)<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Ainslie, J. et al. (2023). GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. EMNLP.">3</a>]</sup>, и благодаря ему всё, что модель обязана помнить о каждом токене, пока пишет (раздел 11), занимает вчетверо меньше места.

В полносвязном слое три матрицы, `gate`, `up` и `down`: это SwiGLU (раздел 7). Норм в каждом слое две, и в каждой всего по одному вектору, масштаб без сдвига: это RMSNorm (раздел 6).

Стоят нормы перед вниманием и перед полносвязным слоем. Имена это выдают, хоть и не сразу: `post_attention` здесь значит «после внимания, но до полносвязного слоя». Такой порядок и называется pre-norm (раздел 5). На восемь миллиардов параметров не нашлось ни одного смещения (bias). Нет нигде и таблицы позиций, потому что их вычисляет RoPE (раздел 8).

## 2. Что возьмём и как проверим
{: id="2-the-plan"}

Из всего этого нам пригодятся четыре изменения. Внимание с группами запросов уступим большим моделям: оно бережёт память, когда голов много, а контекст длинный. При наших четырёх головах и предложениях в дюжину токенов беречь нечего.

Энкодер выбрасывать не станем, хотя Llama обходится одним декодером. Ей проще, она всего лишь продолжает текст, а переводчику сначала нужно прочесть исходное предложение целиком. Так что каждое изменение достанется обеим стопкам слоёв.

Действовать будем по **лестнице абляций** (ablation ladder). Абляцией называют опыт, в котором у модели заменяют одну деталь и смотрят, как она после этого справится. Начнём с устройства 2017 года и пойдём вверх, внося по одному изменению. Все модели учатся одинаковое число шагов, на одних и тех же данных и с одним и тем же зерном.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/05/ru/ladder-light.png" width="760" alt="Лестница из пяти моделей, где на каждой ступени добавлено одно изменение. За устройством 2017 года идут pre-norm, RMSNorm, SwiGLU и RoPE. Все модели учатся на одних данных с одним бюджетом и измеряются одинаково, а модель 2017 года обучена дважды, с двумя зёрнами, чтобы увидеть, насколько оценки меняет один лишь случай" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/05/ru/ladder-dark.png" width="760" alt="Лестница из пяти моделей, где на каждой ступени добавлено одно изменение. За устройством 2017 года идут pre-norm, RMSNorm, SwiGLU и RoPE. Все модели учатся на одних данных с одним бюджетом и измеряются одинаково, а модель 2017 года обучена дважды, с двумя зёрнами, чтобы увидеть, насколько оценки меняет один лишь случай" loading="lazy">

Соседние ступени отличаются одним изменением, и всю разницу между ними можно записать на его счёт. Почти всю: изменения способны влиять друг на друга, да и порядок ступеней мы выбрали сами.

RMSNorm идёт после pre-norm, потому что и в Llama она стоит перед подслоем. Чтобы проверить все сочетания, пришлось бы обучить шестнадцать моделей, а бесплатной видеокарты хватает на шесть запусков.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Самый важный из запусков — шестой, хотя в статьях его пропускают на удивление часто. Это снова устройство 2017 года, но с другим зерном. Две модели 2017 года различаются одной лишь случайностью, и разница между ними служит меркой для всех остальных.
</div>

## 3. Данные и цикл обучения из третьего урока
{: id="3-data-and-the-training-loop-of-lesson-3"}

Данные и токенизатор первого урока забираем с Hub:

```python
tokenizer_path = hf_hub_download("xmarva/tfs-bpe-en-ru-16k", "tokenizer.json")
tokenizer = Tokenizer.from_file(tokenizer_path)
splits = {}
for name in ["train", "validation", "test"]:
    path = hf_hub_download("xmarva/tfs-tatoeba-en-ru", f"data/{name}.parquet",
                           repo_type="dataset")
    splits[name] = pd.read_parquet(path)
train, valid, test = splits["train"], splits["validation"], splits["test"]
if SMOKE:
    train = train.sample(3_000, random_state=SEED)
    valid = valid.head(300)
    test = test.sample(300, random_state=SEED)

VOCAB_SIZE = tokenizer.get_vocab_size()
PAD = tokenizer.token_to_id("<pad>")
BOS = tokenizer.token_to_id("<bos>")
EOS = tokenizer.token_to_id("<eos>")
print("train:", len(train), "validation:", len(valid), "test:", len(test))
```

<pre class="tfs-printed" markdown="0"><code>train: 508093 validation: 10370 test: 36385</code></pre>

Цикл обучения из третьего урока лежит теперь в пакете курса под именем `tfs.training`, и ни строчки в нём не изменилось. Там те же батчи примерно по 6000 токенов, где соседствуют предложения похожей длины, та же перекрёстная энтропия со сглаживанием меток, те же Adam, обрезка градиента и смешанная точность.

```python
def encode_all(sentences):
    return [encoding.ids for encoding in tokenizer.encode_batch(list(sentences))]


train_src, train_tgt = encode_all(train.en), encode_all(train.ru)
valid_src, valid_tgt = encode_all(valid.en), encode_all(valid.ru)

MAX_LEN = 64  # lesson 3 left out the few longer pairs
keep = []
for i in range(len(train_src)):
    if len(train_src[i]) <= MAX_LEN and len(train_tgt[i]) + 1 <= MAX_LEN:
        keep.append(i)

special = {"pad_id": PAD, "bos_id": BOS, "eos_id": EOS}
train_batches = training.make_batches(train_src, train_tgt, keep, 6_000, **special)
valid_rows = range(len(valid_src))
valid_batches = training.make_batches(valid_src, valid_tgt, valid_rows, 6_000, **special)
print("training batches:", len(train_batches), "validation batches:", len(valid_batches))
```

<pre class="tfs-printed" markdown="0"><code>training batches: 814 validation batches: 22</code></pre>

## 4. Слитное внимание
{: id="4-fused-attention"}

Нам предстоит обучить десять моделей, поэтому начнём с изменения, которое ускорит каждую из них, а на результатах не скажется никак.

Внимание, каким мы его написали во втором уроке, делает три шага, и на каждом видеокарта заново проходит по своей памяти. Сначала она вычисляет оценки $$QK^\top$$, матрицу из $$T \times T$$ чисел на каждую голову, и записывает их в память. Потом читает их ради softmax и записывает веса. Потом читает веса, чтобы умножить их на $$V$$.

**FlashAttention**<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Dao, T. et al. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS.">4</a>]</sup> считает в точности то же самое, но кусочками, которые целиком помещаются в быструю память на самом кристалле видеокарты, и матрица $$T \times T$$ в медленную память вообще не попадает. Никакого приближения тут нет, арифметика прежняя, просто выполняется она в другом порядке.

В PyTorch такие ядра (так называют программы, которые выполняет сама видеокарта) спрятаны за одной функцией, `F.scaled_dot_product_attention`, и она сама выбирает самое быстрое из доступных. Для FlashAttention карта T4 старовата, поэтому ей достанется другое ядро, которое тоже бережёт память и тоже обходит матрицу по частям. Внимание, где все шаги слиты в одно ядро, и называют слитным.

Возьмём внимание второго урока с одной поправкой: маска теперь булева, и `True` в ней стоит там, где позицию можно видеть. Такую же маску ждёт и слитная функция. Заодно проверим, что наше внимание и слитное дают одно и то же:

```python
def attention(q, k, v, mask=None):
    scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))  # hidden positions get no weight
    return scores.softmax(dim=-1) @ v


q, k, v = (torch.randn(8, 4, 40, 64, device=device) for _ in range(3))
causal = torch.ones(40, 40, dtype=torch.bool, device=device).tril()[None, None]
ours = attention(q, k, v, causal)
fused = F.scaled_dot_product_attention(q, k, v, attn_mask=causal)
assert torch.allclose(ours, fused, atol=1e-5)
print("largest difference:", (ours - fused).abs().max().item())
```

<pre class="tfs-printed" markdown="0"><code>largest difference: 5.960464477539062e-07</code></pre>

Совпали с точностью до округления. Насколько быстрее со слитным вниманием пойдёт обучение, измерим в разделе 9 на целой модели.

## 5. Pre-norm, нормализация перед подслоем
{: id="5-pre-norm"}

Вспомним остаточный поток: вектор $$x_l$$ течёт сквозь стопку слоёв, и каждый слой что-нибудь к нему прибавляет. В устройстве 2017 года поток нормализуют *после* каждого сложения, и называется это post-norm. При pre-norm нормализуют только копию, которая идёт *внутрь* подслоя, а результат прибавляют к нетронутому потоку:

$$\text{post-norm:}\quad x_{l+1} = \mathrm{Norm}\big(x_l + F_l(x_l)\big), \qquad
\text{pre-norm:}\quad x_{l+1} = x_l + F_l\big(\mathrm{Norm}(x_l)\big).$$

Здесь $$F_l$$ — подслой, то есть внимание или полносвязный слой. Развернём формулу pre-norm до самого низа и увидим, что поток наверху состоит из входа и всего, что добавили к нему слои:

$$x_L = x_0 + \sum_{l=0}^{L-1} F_l\big(\mathrm{Norm}(x_l)\big).$$

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/05/ru/blocks-light.png" width="760" alt="В 2017 году норма стояла на главном пути, а в Llama на нём остались одни сложения. Слева блок энкодера 2017 года: самовнимание, сложение, LayerNorm, полносвязный слой с ReLU, снова сложение и LayerNorm. Справа тот же блок в стиле Llama: RMSNorm, самовнимание с вращением позиций, сложение, снова RMSNorm, полносвязный слой SwiGLU и сложение" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/05/ru/blocks-dark.png" width="760" alt="В 2017 году норма стояла на главном пути, а в Llama на нём остались одни сложения. Слева блок энкодера 2017 года: самовнимание, сложение, LayerNorm, полносвязный слой с ReLU, снова сложение и LayerNorm. Справа тот же блок в стиле Llama: RMSNorm, самовнимание с вращением позиций, сложение, снова RMSNorm, полносвязный слой SwiGLU и сложение" loading="lazy">

Зачем такая перестановка? Градиент идёт той же дорогой, только в обратную сторону. При pre-norm он добирается до каждого слоя напрямую, через сумму, а при post-norm по пути вниз вынужден протискиваться сквозь каждую норму.

[Сюн с соавторами (2020)](https://arxiv.org/abs/2002.04745) показали, к чему это приводит: в начале обучения градиенты при post-norm крупнее всего у самого выхода, и «если при таких градиентах взять большую скорость, обучение теряет устойчивость».

Оттого в третьем уроке нам и понадобился разогрев. При pre-norm, как выяснили те же авторы, можно обойтись без него. В разделе 10 проверим.

<p class="flow"><span>post-norm</span><span>градиенты крупнее всего у выхода</span><span>при большой скорости обучение неустойчиво</span><span>нужен разогрев</span></p>

История у pre-norm вышла немного забавная. Через пять месяцев после той самой статьи 2017 года код её же авторов, [tensor2tensor](https://github.com/tensorflow/tensor2tensor), стал по умолчанию ставить норму перед подслоем.

В этом коде до сих пор лежит комментарий Ноама Шазира, одного из авторов. Post-norm там назван «опубликованной версией трансформера», а о pre-norm сказано, что он, «похоже, лучше подходит моделям, которые труднее обучать, так что ему, наверное, и следует стоять по умолчанию». GPT-2 в 2019 году перенесла норму «на вход каждого подблока», GPT-3 её там и оставила, а Llama ссылается на GPT-3.

Одна оговорка касается прямо нас. [Ван с соавторами (2019)](https://aclanthology.org/P19-1176/) обнаружили, что в неглубоких моделях pre-norm слегка *отстаёт* от post-norm, а у нас в каждой стопке всего три слоя.

В коде вся разница в том, где стоит единственный вызов. Но одно следствие pre-norm легко проглядеть: сам поток никогда не нормализуется, поэтому в конце стопки, перед выходным слоем, ставят ещё одну, отдельную норму.

```python
def residual(x, sublayer, norm, dropout, pre_norm):
    if pre_norm:
        return x + dropout(sublayer(norm(x)))  # normalize the copy, add to the stream
    return norm(x + dropout(sublayer(x)))  # 2017: add, then normalize the stream
```

## 6. RMSNorm, или LayerNorm налегке
{: id="6-rmsnorm"}

LayerNorm из второго урока вычитает из вектора среднее его $$d$$ чисел и делит на стандартное отклонение, а потом применяет выученные масштаб $$\mathbf{g}$$ и сдвиг $$\mathbf{b}$$. **RMSNorm**<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Zhang, B., Sennrich, R. (2019). Root Mean Square Layer Normalization. NeurIPS.">5</a>]</sup> отменяет половину этой работы: ничего не вычитает и ничего не прибавляет, а только делит на корень из среднего квадрата (root mean square) и умножает на масштаб:

$$\mathrm{LayerNorm}(\mathbf{x}) = \mathbf{g} \odot \frac{\mathbf{x} - \mu}{\sqrt{\sigma^2 + \epsilon}} +
\mathbf{b}, \qquad \mathrm{RMSNorm}(\mathbf{x}) = \mathbf{g} \odot \frac{\mathbf{x}}{\sqrt{\frac{1}{d}
\sum_{i=1}^{d} x_i^2 + \epsilon}}.$$

Здесь $$\mu$$ и $$\sigma^2$$ — среднее и дисперсия $$d$$ чисел самого вектора, $$\epsilon$$ — маленькая постоянная, которая бережёт от деления на ноль, $$\odot$$ — поэлементное умножение. Вот обе нормы на одном и том же векторе:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/05/ru/norms-light.png" width="760" alt="LayerNorm собирает числа вокруг нуля, а RMSNorm только меняет их масштаб. Слева восемь чисел на входе. LayerNorm вычитает их среднее и делит на стандартное отклонение, поэтому результат ложится по обе стороны нуля. RMSNorm только делит на корень из среднего квадрата, и узор остаётся приподнятым над нулём" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/05/ru/norms-dark.png" width="760" alt="LayerNorm собирает числа вокруг нуля, а RMSNorm только меняет их масштаб. Слева восемь чисел на входе. LayerNorm вычитает их среднее и делит на стандартное отклонение, поэтому результат ложится по обе стороны нуля. RMSNorm только делит на корень из среднего квадрата, и узор остаётся приподнятым над нулём" loading="lazy">

Чжан и Сеннрих поставили на то, что вся польза LayerNorm в масштабировании, которое держит величину векторов в узде, а без вычитания среднего можно обойтись. Экономия на каждом векторе копеечная: одно среднее и одно вычитание.

На трансформере-переводчике BLEU у них вышел вровень с LayerNorm, а обучение ускорилось примерно на 7 %. «7–64 %», обещанные в аннотации статьи, получены на других моделях. Семь процентов — прибавка скромная, но когда модель месяцами учат на тысячах видеокарт, из таких копеек складываются очень большие деньги.

Средний квадрат считают во float32, даже если всё остальное идёт с половинной точностью: на суммах вроде этой, где складывают квадраты тысячи чисел, float16 как раз и ошибается (третий урок, раздел 6).

```python
class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))  # g; there is no b

    def forward(self, x):
        x32 = x.float()
        mean_square = x32.pow(2).mean(dim=-1, keepdim=True)
        normed = x32 * torch.rsqrt(mean_square + self.eps)  # rsqrt: 1 / sqrt
        return (normed * self.weight).to(x.dtype)


x = torch.randn(8, 16, 256)
ours = RMSNorm(256)(x)
theirs = nn.RMSNorm(256, eps=1e-6)(x)  # PyTorch's own, since version 2.4
assert torch.allclose(ours, theirs, atol=1e-6)
print("RMSNorm agrees with torch.nn.RMSNorm")
```

<pre class="tfs-printed" markdown="0"><code>RMSNorm agrees with torch.nn.RMSNorm</code></pre>

## 7. SwiGLU, полносвязный слой с вентилем
{: id="7-swiglu"}

Полносвязный слой 2017 года состоит из двух матриц, между которыми стоит ReLU. В **SwiGLU**<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Shazeer, N. (2020). GLU Variants Improve Transformer.">6</a>]</sup> матриц три. Выход первой проходит через функцию активации и становится **вентилем** (gate): на него поэлементно умножают выход второй, а произведение отдают третьей:

$$\mathrm{FFN}_{\text{ReLU}}(x) = \max(0,\, xW_1 + b_1)\, W_2 + b_2, \qquad
\mathrm{FFN}_{\text{SwiGLU}}(x) = \big(\mathrm{SiLU}(xW_{\text{gate}}) \odot xW_{\text{up}}\big)\, W_{\text{down}}.$$

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/05/ru/swiglu-light.png" width="760" alt="В SwiGLU одна матрица решает, сколько пропустить из другой. В 2017 году x умножают на W₁, пропускают через ReLU и умножают на W₂. В SwiGLU x идёт сразу через две матрицы, результат первой проходит SiLU и становится вентилем, его поэлементно умножают на результат второй, и произведение проходит третью матрицу. Матриц стало три, поэтому каждая сужена до двух третей, чтобы число весов осталось прежним" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/05/ru/swiglu-dark.png" width="760" alt="В SwiGLU одна матрица решает, сколько пропустить из другой. В 2017 году x умножают на W₁, пропускают через ReLU и умножают на W₂. В SwiGLU x идёт сразу через две матрицы, результат первой проходит SiLU и становится вентилем, его поэлементно умножают на результат второй, и произведение проходит третью матрицу. Матриц стало три, поэтому каждая сужена до двух третей, чтобы число весов осталось прежним" loading="lazy">

Функцией активации здесь служит **SiLU**: $$\mathrm{SiLU}(z) = z \cdot \sigma(z)$$, где $$\sigma$$ — логистическая сигмоида. В статье SiLU зовётся Swish, отсюда и название слоя. Нарисуем её рядом с ReLU:

```python
z = torch.linspace(-5, 3, 400)
fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.plot(z, torch.relu(z), color=COLORS["muted"], label="ReLU")
ax.plot(z, F.silu(z), color=COLORS["enc"], label="SiLU(z) = z·σ(z)")
ax.axhline(0, color=COLORS["line"], linewidth=0.8)
ax.set_xlabel("z")
ax.set_title("ReLU and SiLU")
ax.legend()
plt.show()
print("smallest value of SiLU:", round(F.silu(z).min().item(), 3))
```

<img class="tfs-output" src="/assets/posts/tfs/05/ru/output-01.png" alt="SiLU повторяет ReLU, только без острого угла. При отрицательных z кривая уходит чуть ниже нуля, при больших положительных почти сливается с прямой" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>smallest value of SiLU: -0.278</code></pre>

Перед нами та же ReLU со скруглённым углом: всюду гладкая, при отрицательных входах чуть ниже нуля, при больших почти совпадает с самим входом. Но главная перемена в другом. В слое с ReLU каждый скрытый нейрон включён или выключен в зависимости от одной проекции входа, а в SwiGLU одна проекция плавно решает, какую долю другой пропустить дальше.

Почему это должно работать лучше, точно не знает никто, включая самого автора. Статью он закончил так:

<blockquote class="pull" markdown="1">
Объяснить, почему эти архитектуры, по всей видимости, работают, мы не берёмся; их успех, как и всё прочее, мы приписываем божественной милости.

<cite>Ноам Шазир, GLU Variants Improve Transformer (2020)</cite>
</blockquote>

Милость милостью, а проверку в Google, о которой шла речь в начале урока, SwiGLU выдержал одним из немногих.

Три матрицы вместо двух означали бы лишние веса. Чтобы сравнение было честным, скрытый слой сужают до двух третей прежней ширины. Так сделано в статье и в первой Llama, а мы ещё и округлим ширину до числа, кратного 8: видеокарты такие любят.

```python
class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class FeedForward(nn.Module):  # lesson 2's, for comparison
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear2(torch.relu(self.linear1(x)))


def swiglu_width(d_ff, multiple=8):
    return multiple * round(2 * d_ff / 3 / multiple)


def parameters(module):
    return sum(p.numel() for p in module.parameters())


print("ReLU, d_ff = 1024:", parameters(FeedForward(256, 1024)))
print(f"SwiGLU, d_ff = {swiglu_width(1024)}:", parameters(SwiGLU(256, swiglu_width(1024))))
```

<pre class="tfs-printed" markdown="0"><code>ReLU, d_ff = 1024: 525568
SwiGLU, d_ff = 680: 522240</code></pre>

Две матрицы полной ширины и три, суженные до двух третей, весят почти одинаково: разница меньше процента.

## 8. RoPE поворачивает запросы и ключи
{: id="8-rotary-position-embeddings"}

Во втором уроке мы прибавляли к эмбеддингу каждого токена вектор синусоид, и по нему модель узнавала, где этот токен стоит. С той минуты позиция путешествует внутри вектора через все слои, вперемешку со смыслом.

**RoPE**, вращательный эмбеддинг позиций (rotary position embedding)<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Su, J. et al. (2021). RoFormer: Enhanced Transformer with Rotary Position Embedding.">7</a>]</sup>, к эмбеддингам ничего не прибавляет. Он работает внутри внимания: перед скалярным произведением каждый запрос и каждый ключ поворачивают на угол, который растёт вместе с позицией токена.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/05/ru/rope-light.png" width="760" alt="Угол между запросом и ключом зависит только от расстояния между токенами. Запрос токена на позиции m повёрнут на m·θ, ключ токена на позиции n — на n·θ, поэтому угол между ними меняется на (n − m)·θ. На всех трёх рисунках между токенами две позиции, и угол всюду один и тот же, 107°, где бы пара ни стояла" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/05/ru/rope-dark.png" width="760" alt="Угол между запросом и ключом зависит только от расстояния между токенами. Запрос токена на позиции m повёрнут на m·θ, ключ токена на позиции n — на n·θ, поэтому угол между ними меняется на (n − m)·θ. На всех трёх рисунках между токенами две позиции, и угол всюду один и тот же, 107°, где бы пара ни стояла" loading="lazy">

Запрос или ключ, а в нём $$d_k$$ чисел, разбивают на пары, и каждую пару поворачивают, как точку на плоскости. Если токен стоит на позиции $$m$$, пара $$i$$ поворачивается на угол $$m\theta_i$$:

$$\begin{pmatrix} q'_{2i} \\ q'_{2i+1} \end{pmatrix} = \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\
\sin m\theta_i & \cos m\theta_i \end{pmatrix} \begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix}, \qquad
\theta_i = b^{-2i/d_k},\quad i = 0, \dots, \tfrac{d_k}{2} - 1.$$

Обозначим поворот на угол $$\alpha$$ через $$R(\alpha)$$. Транспонированная матрица поворота вращает обратно, $$R(\alpha)^\top =
R(-\alpha)$$, а углы последовательных поворотов складываются, поэтому запрос на позиции $$m$$ и ключ на позиции $$n$$ дают

$$\big(R(m\theta)\,q\big)^\top \big(R(n\theta)\,k\big) = q^\top R(-m\theta) R(n\theta)\, k = q^\top
R\big((n - m)\theta\big)\, k.$$

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Оценка внимания зависит от позиций только через $$n - m$$, расстояние между двумя токенами. Такую позицию называют **относительной**, и внимание получает её напрямую. С синусоидами 2017 года оставалось лишь надеяться, что модель додумается до неё сама.
</div>

Пары вращаются с разной скоростью. При $$b = 10\,000$$ первая поворачивается на радиан за токен, а последней на один оборот нужны десятки тысяч токенов. Полный оборот пары $$i$$ занимает $$2\pi / \theta_i$$ токенов:

```python
def rope_angles(max_len, d_k, base=10_000):
    theta = base ** (-torch.arange(0, d_k, 2) / d_k)  # one speed per pair: (d_k / 2,)
    positions = torch.arange(max_len)
    return positions[:, None] * theta[None, :]  # the angle m·θ_i: (max_len, d_k / 2)


d_k = 256 // 4  # our heads
wavelengths = 2 * math.pi / rope_angles(2, d_k)[1]  # tokens per full turn, pair by pair
llama_wavelengths = 2 * math.pi / rope_angles(2, 128, base=llama["rope_theta"])[1]

fig, ax = plt.subplots(figsize=(6.4, 3))
label = "ours: d_k = 64, b = 10 000"
ax.plot(wavelengths, "o", color=COLORS["enc"], markersize=4, label=label)
label = f"Llama 3.1: d_k = 128, b = {llama['rope_theta']:,.0f}"
ax.plot(llama_wavelengths, ".", color=COLORS["att"], markersize=3, label=label)
ax.axhline(MAX_LEN, color=COLORS["dec"], linestyle=(0, (3, 3)), linewidth=1)
ax.text(40, MAX_LEN * 1.4, "our longest training sentence", fontsize=9, color=COLORS["dec"])
ax.set_yscale("log")
ax.set_xlabel("pair i")
ax.set_ylabel("tokens per full turn")
ax.set_title("Every pair rotates at its own speed")
ax.legend(fontsize=9)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/05/ru/output-02.png" alt="Чем дальше пара по счёту, тем медленнее она вращается. Слева направо растёт номер пары, снизу вверх, по логарифмической шкале, — число токенов на полный оборот. У нашей модели оборот занимает от нескольких токенов до десятков тысяч, у Llama 3.1 пар вдвое больше, и последней нужны миллионы. Пунктиром отмечена длина нашего самого длинного обучающего предложения" loading="lazy">

За самое длинное из наших предложений быстрые пары успевают обернуться много раз, а медленные едва трогаются с места. Вместе они, как стрелки часов, различают и близкие позиции, и далёкие. У Llama пар вдвое больше, а основание $$b$$ больше в пятьдесят раз, и самой медленной паре на один оборот нужны уже миллионы токенов. Поэтому даже в контексте из многих тысяч токенов далёкие друг от друга позиции по-прежнему получают разные углы.

Код поворачивает все пары разом: берёт чётные и нечётные числа каждого запроса или ключа и вращает каждую пару на её собственный угол.

```python
def apply_rope(x, angles):
    # x: (B, H, T, d_k); angles: (T, d_k / 2), one angle per position and pair
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    even, odd = x[..., 0::2], x[..., 1::2]
    rotated = torch.empty_like(x)
    rotated[..., 0::2] = even * cos - odd * sin
    rotated[..., 1::2] = even * sin + odd * cos
    return rotated
```

Проверим себя дважды. По нашей выкладке важна только разность $$n - m$$, значит, если сдвинуть запрос и ключ на одинаковое число позиций, все оценки обязаны остаться прежними. А в исходном коде Llama от самой Meta тот же поворот вычислен иначе, через комплексные числа: пару $$(a, b)$$ записывают числом $$a + ib$$, и умножение на $$e^{im\theta_i}$$ поворачивает её на $$m\theta_i$$. Наш поворот должен совпасть и с этим.

```python
q, k = torch.randn(1, 1, 30, 64), torch.randn(1, 1, 30, 64)
angles = rope_angles(100, 64)
scores_here = apply_rope(q, angles[:30]) @ apply_rope(k, angles[:30]).transpose(-1, -2)
scores_later = apply_rope(q, angles[7:37]) @ apply_rope(k, angles[7:37]).transpose(-1, -2)
assert torch.allclose(scores_here, scores_later, atol=1e-4)

# Meta's way (llama/model.py): pairs as complex numbers, times e^(i·angle)
q_complex = torch.view_as_complex(q.reshape(1, 1, 30, 32, 2))
rotation = torch.polar(torch.ones(30, 32), angles[:30])  # e^(i·m·θ_i)
meta = torch.view_as_real(q_complex * rotation).flatten(-2)
assert torch.allclose(meta, apply_rope(q, angles[:30]), atol=1e-6)
print("shift-invariant, and equal to the complex-number version")
```

<pre class="tfs-printed" markdown="0"><code>shift-invariant, and equal to the complex-number version</code></pre>

Куда же поставить RoPE в переводчике? В Llama есть одно только самовнимание. У нас оно есть в обеих половинах модели: в энкодере английские токены сравниваются с английскими, в декодере — русские с русскими, и там RoPE делает то же, что в Llama.

Перекрёстное внимание сравнивает русскую позицию с английской. Стоят они в разных предложениях, и разность их номеров ничего особенного не означает. Поэтому здесь мы ничего не вращаем, а соответствие между языками модель пусть выучивает по одному содержанию. Что это ей по силам, показали карты внимания третьего урока.

## 9. Модель с переключателями
{: id="9-the-model-with-every-change-behind-a-switch"}

Соберём все детали в одну модель с тремя переключателями: `norm` (`post` как в 2017 году, `pre` для pre-norm с LayerNorm, `rms` для pre-norm с RMSNorm), `ffn` (`relu` или `swiglu`) и `pos` (`sinusoidal` или `rope`).

Имена параметров остались из второго урока, и неспроста: так в модель с настройками 2017 года можно загрузить обученные веса третьего. Надёжнее проверки, что ничего лишнего мы не задели, не придумать.

Начнём с внимания. Оно принимает углы RoPE для запросов и ключей (в перекрёстном внимании их нет), пользуется слитной функцией и умеет работать со словарём `cache`, о котором расскажет раздел 11.

```python
class Attention(nn.Module):
    def __init__(self, d_model, n_heads, fused=True):
        super().__init__()
        self.n_heads, self.d_k, self.fused = n_heads, d_model // n_heads, fused
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def split_heads(self, x):
        batch, length, _ = x.shape
        return x.view(batch, length, self.n_heads, self.d_k).transpose(1, 2)

    def keys_values(self, x, angles=None):
        k, v = self.split_heads(self.w_k(x)), self.split_heads(self.w_v(x))
        if angles is not None:
            k = apply_rope(k, angles)
        return k, v

    def forward(self, x_query, x_key_value, mask, angles=None, cache=None):
        q = self.split_heads(self.w_q(x_query))
        if angles is not None:
            q = apply_rope(q, angles)
        if cache is not None and cache.get("fixed"):  # cross-attention, once (section 11)
            k, v = cache["k"], cache["v"]
        else:
            k, v = self.keys_values(x_key_value, angles)
            if cache is not None:  # self-attention: the cached past plus the new ones
                if "k" in cache:
                    k = torch.cat([cache["k"], k], dim=2)
                    v = torch.cat([cache["v"], v], dim=2)
                cache["k"], cache["v"] = k, v
        if self.fused:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            out = attention(q, k, v, mask)
        batch, _, length, _ = out.shape
        return self.w_o(out.transpose(1, 2).reshape(batch, length, -1))
```

Блок у нас один на энкодер и на декодер, только у декодера посередине стоит ещё и перекрёстное внимание. Каждый подслой проходит через `residual` из раздела 5.

```python
class Block(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout, cross, setup):
        super().__init__()
        self.pre_norm = setup["norm"] != "post"
        Norm = RMSNorm if setup["norm"] == "rms" else nn.LayerNorm
        fused = setup.get("fused", True)
        self.self_attention = Attention(d_model, n_heads, fused)
        self.cross_attention = Attention(d_model, n_heads, fused) if cross else None
        if setup["ffn"] == "swiglu":
            self.feed_forward = SwiGLU(d_model, swiglu_width(d_ff))
        else:
            self.feed_forward = FeedForward(d_model, d_ff)
        self.norm1, self.norm2 = Norm(d_model), Norm(d_model)
        if cross:
            self.norm3 = Norm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask, angles, memory=None, memory_mask=None, cache=None):
        def sub(x, sublayer, norm):
            return residual(x, sublayer, norm, self.dropout, self.pre_norm)

        own = cache["self"] if cache else None
        x = sub(x, lambda h: self.self_attention(h, h, mask, angles, own), self.norm1)
        if self.cross_attention is None:  # an encoder block
            return sub(x, self.feed_forward, self.norm2)
        other = cache["cross"] if cache else None

        def cross(h):
            return self.cross_attention(h, memory, memory_mask, cache=other)

        x = sub(x, cross, self.norm2)
        return sub(x, self.feed_forward, self.norm3)
```

И наконец, вся модель. С RoPE прибавлять синусоиды не нужно, хватает таблицы углов, а с pre-norm каждая стопка заканчивается собственной нормой. Всё остальное взято из второго урока.

```python
class Seq2Seq(nn.Module):
    def __init__(self, setup, vocab_size, d_model=256, n_heads=4, d_ff=1024, n_layers=3,
                 dropout=0.1, pad_id=0, max_len=256):
        super().__init__()
        self.setup, self.d_model, self.pad_id = setup, d_model, pad_id
        self.embedding = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=d_model**-0.5)
        if setup["pos"] == "sinusoidal":
            self.register_buffer("pe", positional_encoding(max_len, d_model))
        else:
            self.register_buffer("angles", rope_angles(max_len, d_model // n_heads))
        args = (d_model, n_heads, d_ff, dropout)
        self.encoder = nn.ModuleList([Block(*args, False, setup) for _ in range(n_layers)])
        self.decoder = nn.ModuleList([Block(*args, True, setup) for _ in range(n_layers)])
        self.dropout = nn.Dropout(dropout)
        if setup["norm"] != "post":  # pre-norm: one more norm at the end of each stack
            Norm = RMSNorm if setup["norm"] == "rms" else nn.LayerNorm
            self.encoder_norm, self.decoder_norm = Norm(d_model), Norm(d_model)

    def embed(self, ids, start=0):
        x = self.embedding(ids) * math.sqrt(self.d_model)
        if self.setup["pos"] == "sinusoidal":
            x = x + self.pe[start : start + ids.shape[1]]
        return self.dropout(x)

    def rope(self, length, start=0):
        if self.setup["pos"] != "rope":
            return None
        return self.angles[start : start + length]

    def encode(self, src):
        mask = (src != self.pad_id)[:, None, None, :]  # (B, 1, 1, S): which keys are real
        x = self.embed(src)
        for layer in self.encoder:
            x = layer(x, mask, self.rope(src.shape[1]))
        return self.encoder_norm(x) if self.setup["norm"] != "post" else x

    def decode(self, tgt, memory, src):
        length = tgt.shape[1]
        causal = torch.ones(length, length, dtype=torch.bool, device=tgt.device).tril()
        mask = causal[None, None] & (tgt != self.pad_id)[:, None, None, :]
        memory_mask = (src != self.pad_id)[:, None, None, :]
        x = self.embed(tgt)
        for layer in self.decoder:
            x = layer(x, mask, self.rope(length), memory, memory_mask)
        if self.setup["norm"] != "post":
            x = self.decoder_norm(x)
        return x @ self.embedding.weight.T

    def forward(self, src, tgt):
        return self.decode(tgt, self.encode(src), src)
```

Все пять ступеней лестницы теперь умещаются в пять строчек:

```python
VARIANTS = {
    "2017": {"norm": "post", "ffn": "relu", "pos": "sinusoidal"},
    "+ pre-norm": {"norm": "pre", "ffn": "relu", "pos": "sinusoidal"},
    "+ RMSNorm": {"norm": "rms", "ffn": "relu", "pos": "sinusoidal"},
    "+ SwiGLU": {"norm": "rms", "ffn": "swiglu", "pos": "sinusoidal"},
    "+ RoPE": {"norm": "rms", "ffn": "swiglu", "pos": "rope"},
}


def new_model(setup, seed=SEED):
    torch.manual_seed(seed)  # the same starting weights wherever the shapes allow
    return Seq2Seq(setup, VOCAB_SIZE, pad_id=PAD).to(device)


rows = []
for name, setup in VARIANTS.items():
    rows.append({"model": name, "parameters": parameters(new_model(setup))})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">parameters</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2017</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9,625,600</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ pre-norm</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9,626,624</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ RMSNorm</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9,622,272</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ SwiGLU</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9,602,304</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ RoPE</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9,602,304</td></tr></tbody></table></div>

Pre-norm добавляет две нормы, RMSNorm отбрасывает сдвиги, SwiGLU отличается от ReLU меньше чем на процент, а RoPE не убавляет ничего: синусоиды никто и не обучал. Модели вышли почти одного размера, так что сравнивать мы будем только их устройство.

Осталась самая строгая проверка: модель с настройками 2017 года обязана *быть* моделью третьего урока. Загрузим в неё обученные тогда веса и сравним выходы двух моделей на батче валидационных предложений.

```python
MODEL_REPO = "xmarva/tfs-transformer-en-ru"
with open(hf_hub_download(MODEL_REPO, "config.json")) as f:
    CONFIG = json.load(f)
lesson3 = Transformer(**CONFIG).to(device).eval()
lesson3.load_state_dict(load_file(hf_hub_download(MODEL_REPO, "model.safetensors")))

rebuilt = new_model(VARIANTS["2017"]).eval()
rebuilt.load_state_dict(lesson3.state_dict())  # every name must match, nothing left over
src_ids, tgt_in, _ = (t.to(device) for t in valid_batches[0])
with torch.no_grad():
    difference = (lesson3(src_ids, tgt_in) - rebuilt(src_ids, tgt_in)).abs().max().item()
assert difference < 1e-3
print("largest difference from lesson 3's model:", difference)
```

<pre class="tfs-printed" markdown="0"><code>largest difference from lesson 3&#x27;s model: 1.1444091796875e-05</code></pre>

Разница — одно лишь округление: слитная функция складывает те же числа в другом порядке. Значит, первая ступень лестницы и есть модель третьего урока, а остальные отличаются от неё своими переключателями и больше ничем.

Сколько времени слитное внимание сберегает при обучении? Измерим на модели 2017 года: дадим видеокарте несколько шагов на разгон, а потом засечём время, по нескольку десятков шагов каждым способом.

```python
def ms_per_step(model, n_steps=30):
    optimizer = training.adam(model)
    run = dict(pad_id=PAD, device=device)
    training.train_steps(model, optimizer, train_batches, lambda step: 1e-4, 5, **run)
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    training.train_steps(model, optimizer, train_batches, lambda step: 1e-4, n_steps, **run)
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - start) / n_steps * 1000


TIMING_STEPS = 30 if not SMOKE else 2
manual = ms_per_step(new_model({**VARIANTS["2017"], "fused": False}), TIMING_STEPS)
fused = ms_per_step(new_model(VARIANTS["2017"]), TIMING_STEPS)
print(f"lesson 2's attention: {manual:.0f} ms per step; fused: {fused:.0f} ms per step")
```

<pre class="tfs-printed" markdown="0"><code>lesson 2&#x27;s attention: 65 ms per step; fused: 62 ms per step</code></pre>

Экономия вышла скромная. В наших предложениях по дюжине токенов, матрицы $$T \times T$$ крошечные, и время уходит на другое. Выигрыш от FlashAttention растёт с длиной последовательности, оттого ею и пользуются все модели с длинным контекстом. Нам достались проценты, зато даром и при тех же результатах.

## 10. Поднимаемся по лестнице абляций
{: id="10-the-ablation-ladder"}

### Можно ли обойтись без разогрева
{: id="first-warm-up"}

В разделе 5 было обещано, что pre-norm обходится без разогрева. Что бывает без него с моделью 2017 года, показал третий урок: её учили 1500 шагов на высокой постоянной скорости, и потеря застряла. Повторим тот опыт, поставив рядом модель с pre-norm:

```python
PEAK = 3e-3  # lesson 3's experiment
EXPERIMENT_STEPS = 1_500 if not SMOKE else 10
experiments = [
    ("2017, no warm-up", VARIANTS["2017"], lambda step: PEAK),
    ("2017, warm-up over 1 000 steps", VARIANTS["2017"],
     lambda step: PEAK * min(1.0, step / 1_000)),
    ("pre-norm, no warm-up", VARIANTS["+ pre-norm"], lambda step: PEAK),
]
curves = {}
for name, setup, schedule in experiments:
    random.seed(SEED)
    model = new_model(setup)
    optimizer = training.adam(model)
    run = dict(pad_id=PAD, device=device)
    curves[name] = training.train_steps(model, optimizer, train_batches, schedule,
                                        EXPERIMENT_STEPS, **run)

fig, ax = plt.subplots(figsize=(6.4, 3.2))
colors = [COLORS["dec"], COLORS["muted"], COLORS["enc"]]
for (name, losses), color in zip(curves.items(), colors):
    smooth = pd.Series(losses).rolling(25, min_periods=1).mean()
    ax.plot(smooth, color=color, label=name)
ax.set_xlabel("step")
ax.set_ylabel("training loss (smoothed)")
ax.set_title("A high learning rate from the first step")
ax.legend(fontsize=9)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/05/ru/output-03.png" alt="Без разогрева модель 2017 года застревает, а модель с pre-norm учится. На графике сглаженная потеря на обучении за 1500 шагов. У модели 2017 года без разогрева она держится около 7, у модели с pre-norm опускается примерно до 4,5, а у модели 2017 года с разогревом за 1000 шагов ещё ниже, примерно до 3,3" loading="lazy">

Модель 2017 года снова застряла. А у модели с pre-norm потеря падает с первых же шагов, хотя скорость обучения с самого начала полная.

Впрочем, от модели 2017 года *с* разогревом она отстаёт. Обходиться без разогрева pre-norm умеет, но пользы от него не заменяет.

### Пять моделей, один бюджет
{: id="five-models-one-budget"}

Теперь каждая модель учится одинаковое число шагов на одних и тех же батчах, с одним расписанием и одним зерном. Расписание пришлось укоротить: в третьем уроке разогрев длился почти пять эпох и занял бы здесь чуть ли не весь запуск. Скорость обучения доходит до того же пика, но за 1000 шагов, а потом так же убывает, как $$1/\sqrt{t}$$.

Пять эпох на модель заметно меньше, чем двадцать в третьем уроке. Это обычная для абляций сделка: вместо одной хорошо обученной модели берут много обученных наскоро, в расчёте на то, что помогающее вначале будет помогать и дальше. Верен ли расчёт для итоговой модели, выяснит раздел 12.

```python
ABLATION_EPOCHS = 5 if not SMOKE else 1
ABLATION_PEAK, ABLATION_WARMUP = 1e-3, 1_000


def ablation_schedule(step):
    return ABLATION_PEAK * min(step / ABLATION_WARMUP, math.sqrt(ABLATION_WARMUP / step))


def train_model(setup, epochs, schedule, seed=SEED, checkpoint=None):
    random.seed(seed)
    model = new_model(setup, seed)
    optimizer = training.adam(model)
    history, done, best = [], 0, float("inf")
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        losses = training.train_steps(model, optimizer, train_batches, schedule,
                                      len(train_batches), pad_id=PAD, first_step=done + 1,
                                      device=device)
        done += len(losses)
        loss = training.validation_loss(model, valid_batches, pad_id=PAD, device=device)
        minutes = (time.perf_counter() - start) / 60
        history.append({"epoch": epoch, "validation loss": loss, "minutes": minutes})
        if checkpoint is not None and loss < best:  # keep the best weights
            best = loss
            save_file(model.state_dict(), checkpoint)
    return model, history
```

Запусков шесть: пять ступеней и ещё раз модель 2017 года, с другим зерном. Разница между двумя моделями 2017 года покажет, насколько числа гуляют сами по себе, и если изменение сдвинуло их меньше, оно ничего не доказало. Эта ячейка в уроке самая долгая, так что успеете заварить чай.

```python
RUNS = [(name, setup, SEED) for name, setup in VARIANTS.items()]
RUNS.append(("2017, another seed", VARIANTS["2017"], SEED + 1))

ladder_models, ladder_history = {}, {}
for name, setup, seed in RUNS:
    model, history = train_model(setup, ABLATION_EPOCHS, ablation_schedule, seed)
    ladder_models[name], ladder_history[name] = model, history
    last = history[-1]
    loss, minutes = round(last["validation loss"], 3), round(last["minutes"], 1)
    print(name, "| validation loss", loss, "|", minutes, "min")
```

<pre class="tfs-printed" markdown="0"><code>2017 | validation loss 1.309 | 4.4 min
+ pre-norm | validation loss 1.352 | 4.4 min
+ RMSNorm | validation loss 1.351 | 5.1 min
+ SwiGLU | validation loss 1.296 | 5.3 min
+ RoPE | validation loss 1.269 | 5.7 min
2017, another seed | validation loss 1.337 | 4.4 min</code></pre>

```python
fig, ax = plt.subplots(figsize=(6.4, 3.4))
colors = [COLORS["muted"], COLORS["data"], COLORS["dec"], COLORS["enc"], COLORS["att"],
          COLORS["line"]]
for (name, history), color in zip(ladder_history.items(), colors):
    epochs = [record["epoch"] for record in history]
    losses = [record["validation loss"] for record in history]
    style = (0, (3, 3)) if "seed" in name else "-"
    ax.plot(epochs, losses, marker="o", markersize=3, color=color, linestyle=style,
            label=name)
ax.set_xlabel("epoch")
ax.set_ylabel("validation loss")
ax.set_title("Six models, one budget")
ax.legend(fontsize=8)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/05/ru/output-04.png" alt="Шесть кривых падают почти вместе. Слева направо идут эпохи, снизу вверх растёт потеря на валидации. К пятой эпохе ниже всех модель «+ RoPE», где собраны все четыре изменения, а выше всех «+ pre-norm» и «+ RMSNorm»" loading="lazy">

Кривые падают дружно, и к концу разница между ними невелика. Взгляните в выводе и на минуты: RMSNorm, SwiGLU и RoPE каждый раз понемногу замедляли обучение, хотя RMSNorm обещала его ускорить.

Виновато наше исполнение. RMSNorm и RoPE написаны у нас несколькими мелкими операциями, и каждая отдельно ходит в память видеокарты, а от этого-то и избавляет слитное внимание. В промышленных реализациях их тоже сливают в одно ядро.

Потеря на валидации — это ещё не перевод. Поэтому переведём каждой моделью выборку из 5000 тестовых пар, жадно, как в сравнении четвёртого урока, и оценим переводы его же метриками. BLEU и chrF возьмём из sacreBLEU, с которой мы тогда сверяли собственный код, а COMET из `tfs.comet`, куда вошёл прямой проход, написанный в четвёртом уроке. Но сначала сверим пакет с официальными оценками оттуда же:

```python
comet = Comet(device)
# (source, translation, reference, score from unbabel-comet 2.2.7), as in lesson 4
PACKAGE_SCORES = [
    ("The researcher said she was exhausted.", "Исследователь сказал, что она устала.",
     "Исследовательница сказала, что вымоталась.", 0.873125),
    ("Tom forgot to lock the door.", "Tom forgot to lock the door.",
     "Том забыл запереть дверь.", 0.614086),
]
for source, translation, reference, theirs in PACKAGE_SCORES:
    ours = comet.score([source], [translation], [reference])[0]
    assert abs(ours - theirs) < 1e-4
print("tfs.comet gives the package's scores")
```

<pre class="tfs-printed" markdown="0"><code>tfs.comet gives the package&#x27;s scores</code></pre>

```python
sample = test.sample(min(5_000, len(test)), random_state=SEED).reset_index(drop=True)
rows = []
for name, model in ladder_models.items():
    hypotheses = decoding.greedy(model, tokenizer, list(sample.en))
    sample[name] = hypotheses
    sample[f"COMET {name}"] = comet.score(sample.en, hypotheses, sample.ru)
    rows.append(
        {
            "model": name,
            "validation loss": ladder_history[name][-1]["validation loss"],
            "BLEU": sacrebleu.corpus_bleu(hypotheses, [list(sample.ru)]).score,
            "chrF": sacrebleu.corpus_chrf(hypotheses, [list(sample.ru)]).score,
            "COMET": sample[f"COMET {name}"].mean(),
        }
    )
ladder_scores = pd.DataFrame(rows)
table(ladder_scores, digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">validation loss</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2017</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.309</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34.831</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">53.130</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.820</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ pre-norm</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.352</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34.206</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.647</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.813</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ RMSNorm</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.351</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">33.921</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.530</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.813</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ SwiGLU</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.296</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35.136</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">53.796</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.823</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ RoPE</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.269</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35.718</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">54.302</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.826</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2017, another seed</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.337</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34.232</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">53.185</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.827</td></tr></tbody></table></div>

Начните с последней строки, где стоит модель 2017 года, обученная заново с другим зерном. Всё, кроме случая, осталось прежним, а по COMET два запуска разошлись примерно настолько же, насколько расходятся соседние ступени. Они не согласны даже в том, кто лучше: у второго запуска потеря хуже, зато COMET лучше.

Помните об этом, читая остальную таблицу. С pre-norm потеря выросла, а COMET просел, ровно как предупреждали Ван с соавторами, когда писали о неглубоких моделях. RMSNorm не изменила ничего, но по части качества она ничего и не обещала. Зато SwiGLU и RoPE помогли по обоим счетам.

Какие же из этих различий настоящие? Спросим парный бутстрэп четвёртого урока, причём по COMET, которая там меньше других метрик шумела на отдельных предложениях. Каждую модель сравним с моделью 2017 года на одной и той же тысяче тестовых наборов, составленных заново из наших предложений.

```python
def bootstrap_against(name, baseline="2017", draws=1_000):
    rng = np.random.default_rng(SEED)
    a = sample[f"COMET {name}"].to_numpy()
    b = sample[f"COMET {baseline}"].to_numpy()
    differences = []
    for _ in range(draws):
        rows_drawn = rng.integers(0, len(sample), size=len(sample))  # with replacement
        differences.append(a[rows_drawn].mean() - b[rows_drawn].mean())
    return np.array(differences)


rows = []
for name in ladder_models:
    if name == "2017":
        continue
    differences = bootstrap_against(name)
    low, high = np.percentile(differences, [2.5, 97.5])
    rows.append({"model − 2017": name, "COMET difference": differences.mean(),
                 "95% of draws from": low, "to": high,
                 "better in": f"{(differences > 0).mean():.0%}"})
table(pd.DataFrame(rows), digits=4)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model − 2017</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET difference</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">95% of draws from</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">to</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">better in</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ pre-norm</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.0070</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.0102</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.0036</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ RMSNorm</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.0071</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.0103</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.0039</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ SwiGLU</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0035</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.0001</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0071</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">97%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ RoPE</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0065</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0031</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0098</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2017, another seed</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0069</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0037</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0104</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">100%</td></tr></tbody></table></div>

Бутстрэп уверен почти в каждой строке, даже в той, которая ничего означать не может. Второй запуск модели 2017 года у него лучше первого во всех наборах до единого, и примерно настолько же, насколько ступень RoPE.

Ошибки тут нет. Бутстрэп перебирает тестовые предложения, а обученные модели не трогает, и потому отвечает на вопрос поуже: поменялись бы эти самые модели местами, будь тестовый набор другим.

А привело бы к тому же результату новое обучение? Этого бутстрэп не знает. Между тем достаточно сменить зерно, и ответ изменится: у модели окажутся другие начальные веса, а батчи пойдут в другом порядке.

Измерить это можно, только обучив модели ещё раз. Для курса тем же кодом обучены ещё три модели 2017 года и четыре модели последней ступени, каждая со своим зерном (`seed_runs.py`, рядом с этим ноутбуком), а их оценки опубликованы. Вместе с запусками этого ноутбука выходит по пять на каждую архитектуру:

```python
SEED_RUNS = "xmarva/tfs-seed-runs-en-ru"
path = hf_hub_download(SEED_RUNS, "data/runs.parquet", repo_type="dataset")
seed_runs = pd.read_parquet(path)
columns = ["setup", "seed", "validation loss", "COMET"]

ours = ladder_scores.set_index("model")
here = []  # this notebook's own runs: (setup, seed, name in the ladder)
here.append(("2017", SEED, "2017"))
here.append(("2017", SEED + 1, "2017, another seed"))
here.append(("+ RoPE", SEED, "+ RoPE"))
rows = []
for setup, seed, name in here:
    rows.append({"setup": setup, "seed": seed, "COMET": ours.loc[name, "COMET"],
                 "validation loss": ours.loc[name, "validation loss"]})
other_seeds = seed_runs[seed_runs.epochs == 5][columns]
short_runs = pd.concat([pd.DataFrame(rows), other_seeds], ignore_index=True)

designs = [("2017", COLORS["muted"]), ("+ RoPE", COLORS["att"])]
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9))
for ax, metric in zip(axes, ["COMET", "validation loss"]):
    for k, (setup, color) in enumerate(designs):
        values = short_runs[short_runs.setup == setup][metric].to_numpy()
        offsets = np.linspace(-0.12, 0.12, len(values))  # close values stay visible
        ax.scatter(k + offsets, values, color=color, s=30, zorder=3)
    ax.set_xticks([0, 1], ["2017", "all four changes"])
    ax.set_xlim(-0.6, 1.6)
axes[0].set_title("COMET, five runs of each design")
axes[1].set_title("validation loss")
plt.show()

def design(setup):
    return "2017" if setup == "2017" else "all four changes"


rows = []
for setup, runs in short_runs.groupby("setup", sort=False):
    losses = runs["validation loss"]
    rows.append({"design": design(setup), "runs": len(runs),
                 "COMET from": runs.COMET.min(), "to": runs.COMET.max(),
                 "validation loss from": losses.min(), "to ": losses.max()})
table(pd.DataFrame(rows), digits=4)
```

<img class="tfs-output" src="/assets/posts/tfs/05/ru/output-05.png" alt="По COMET запуски двух архитектур перекрываются, а по потере на валидации нет. Слева COMET, справа потеря, по пять запусков каждой архитектуры с разными зёрнами. Серые точки относятся к модели 2017 года, фиолетовые к модели со всеми четырьмя изменениями" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">design</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">runs</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET from</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">to</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">validation loss from</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">to </th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2017</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8198</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8297</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.3085</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.3374</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all four changes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8263</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8322</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.2605</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.2888</td></tr></tbody></table></div>

<p class="takeaway" markdown="1">Пять запусков одной и той же архитектуры разошлись по COMET примерно на одну сотую. Самая высокая ступень лестницы ничуть не выше.</p>

Одного запуска на изменение и COMET на пяти тысячах предложений слишком мало, чтобы расставить pre-norm, RMSNorm, SwiGLU и RoPE по местам, как бы ни был уверен бутстрэп.

Потеря на валидации устойчивее: у последней ступени она в каждом запуске ниже, чем в любом запуске модели 2017 года. Так что главный вывод лестницы в силе, по крайней мере для потери: все четыре изменения вместе за пять эпох снижают её сильнее, чем устройство 2017 года.

С отдельными ступенями уверенности меньше. Pre-norm и SwiGLU сдвинули потерю сильнее, чем её сдвигает смена зерна, RoPE — примерно настолько же, а RMSNorm не сдвинула вовсе.

Обмануть самого себя проще простого: хватит одного запуска на каждое изменение и таблицы с уверенным видом. Лекарство известно, и платят за него одними вычислениями.

Зачем же тогда оставлять pre-norm? Лестница измеряет качество после пяти эпох, а pre-norm дарит устойчивость: с ним модель обучается без разогрева и выдерживает более высокие скорости обучения. Чем глубже модели, тем это важнее. Много ли это даёт нашей, измерим в шестом уроке, когда будем подбирать скорость обучения.

## 11. KV-кэш, чтобы не считать дважды
{: id="11-a-kv-cache"}

Ещё одно изменение, без которого не обходится ни одна настоящая модель, понадобится уже после обучения, когда модель переводит. Перевод она пишет по одному токену, и декодер третьего урока всякий раз начинает с чистого листа: на шаге $$t$$ он заново превращает в ключи и значения все $$t$$ токенов, хотя новый из них только последний.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/05/ru/kv-cache-light.png" width="760" alt="На пятом шаге с кэшем считают один токен вместо пяти. Без кэша декодер на каждом шаге заново вычисляет ключи и значения всех позиций. С кэшем ключи и значения первых четырёх позиций сохранены с прошлых шагов, и вычислять остаётся только пятые" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/05/ru/kv-cache-dark.png" width="760" alt="На пятом шаге с кэшем считают один токен вместо пяти. Без кэша декодер на каждом шаге заново вычисляет ключи и значения всех позиций. С кэшем ключи и значения первых четырёх позиций сохранены с прошлых шагов, и вычислять остаётся только пятые" loading="lazy">

**KV-кэш** хранит ключи и значения всех слоёв с предыдущих шагов, поэтому на каждом шаге декодеру достаточно дать один, самый новый токен. Каузальная маска больше не нужна: единственный новый запрос вправе смотреть на любой ключ в кэше, ведь позиций из будущего там нет.

Ключи и значения перекрёстного внимания берутся из выхода энкодера, а он, пока предложение переводится, не меняется. Поэтому их вычисляют один раз на предложение.

RoPE тут не помеха: ключ поворачивают на угол его позиции один раз, когда он попадает в кэш, и больше не трогают. С прибавленными синусоидами всё так же просто, потому что позиция пришла вместе с эмбеддингом.

Кэш занимает память, и вот здесь пригождается внимание с группами запросов из раздела 1. Каждый написанный токен оставляет в каждом слое по ключу и по значению на голову, и чем меньше голов ключей и значений, тем меньше копится. Посчитаем по конфигурации Llama:

```python
def cache_bytes_per_token(layers, kv_heads, head_dim, bytes_per_number=2):
    return 2 * layers * kv_heads * head_dim * bytes_per_number  # a key and a value


head_dim = llama["hidden_size"] // llama["num_attention_heads"]
layers = llama["num_hidden_layers"]
with_gqa = cache_bytes_per_token(layers, llama["num_key_value_heads"], head_dim)
without_gqa = cache_bytes_per_token(layers, llama["num_attention_heads"], head_dim)
print(f"Llama 3.1 8B in bfloat16: {with_gqa / 1024:.0f} KiB per token")
print(f"with a key/value head per query head: {without_gqa / 1024:.0f} KiB per token")
print(f"a full context of 128K tokens: {with_gqa * 128 * 1024 / 2**30:.0f} GiB")
```

<pre class="tfs-printed" markdown="0"><code>Llama 3.1 8B in bfloat16: 128 KiB per token
with a key/value head per query head: 512 KiB per token
a full context of 128K tokens: 16 GiB</code></pre>

<p class="takeaway" markdown="1">На полный контекст в 128 тыс. токенов нужно 16 ГиБ. Один-единственный длинный разговор занимает под кэш гигабайты сверх самих весов, поэтому внимание с группами запросов и разошлось так быстро.</p>

Нашей модели с её четырьмя головами хватает нескольких килобайт на токен, а в предложении таких токенов всего дюжина.

Класс `Attention` уже умеет обращаться со словарём `cache` (раздел 9). Функция шага раздаёт слоям декодера по такому словарю, и на ней работает жадное декодирование:

```python
def decode_step(model, token, memory, src, caches, position):
    memory_mask = (src != model.pad_id)[:, None, None, :]
    x = model.embed(token, start=position)  # (B, 1, d_model): only the newest token
    angles = model.rope(1, start=position)
    for layer, cache in zip(model.decoder, caches):
        x = layer(x, None, angles, memory, memory_mask, cache)  # no mask: all keys are past
    if model.setup["norm"] != "post":
        x = model.decoder_norm(x)
    return (x @ model.embedding.weight.T)[:, -1]


@torch.no_grad()
def greedy_cached(model, sentences, max_tokens=60, batch_size=256):
    model.eval()
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
    translations = [None] * len(sentences)
    for start in range(0, len(order), batch_size):
        rows_here = order[start : start + batch_size]
        ids = [tokenizer.encode(sentences[i]).ids for i in rows_here]
        src = training.pad_batch(ids, PAD).to(device)
        memory = model.encode(src)
        caches = []
        for layer in model.decoder:  # cross-attention: keys and values once per sentence
            k, v = layer.cross_attention.keys_values(memory)
            caches.append({"self": {}, "cross": {"fixed": True, "k": k, "v": v}})
        token = torch.full((len(rows_here), 1), BOS, device=device)
        written = []
        done = torch.zeros(len(rows_here), dtype=torch.bool, device=device)
        for position in range(max_tokens):
            scores = decode_step(model, token, memory, src, caches, position)
            next_ids = scores.argmax(dim=-1)
            next_ids[done] = PAD  # a finished sentence only collects padding
            written.append(next_ids)
            done |= next_ids == EOS
            if done.all():
                break
            token = next_ids[:, None]
        written = torch.stack(written, dim=1).tolist()
        for row, i in zip(written, rows_here):
            ids = []
            for token_id in row:
                if token_id in (EOS, PAD):
                    break
                ids.append(token_id)
            translations[i] = tokenizer.decode(ids)
    return translations
```

Кэш не должен изменить ни одного перевода. Проверим это на выборке из раздела 10 с моделью «+ RoPE», а заодно засечём время:

```python
model = ladder_models["+ RoPE"]
sentences = list(dict.fromkeys(sample.en))

start = time.perf_counter()
plain = decoding.greedy(model, tokenizer, sentences)
plain_seconds = time.perf_counter() - start
start = time.perf_counter()
cached = greedy_cached(model, sentences)
cached_seconds = time.perf_counter() - start

same = sum(a == b for a, b in zip(plain, cached))
print(f"same translation: {same} of {len(sentences)}")
print(f"without a cache: {plain_seconds:.1f} s, with: {cached_seconds:.1f} s")
```

<pre class="tfs-printed" markdown="0"><code>same translation: 4796 of 4796
without a cache: 9.7 s, with: 2.9 s</code></pre>

Переводы те же, а времени ушло в несколько раз меньше. И чем длиннее предложение, тем больше выигрыш: без кэша на шаге $$t$$ заново вычисляется $$t$$ позиций, и предложение из $$T$$ токенов обходится примерно в $$T^2/2$$ таких вычислений, а с кэшем — в $$T$$.

## 12. Итоговая модель против прежней
{: id="12-the-final-model"}

На пяти зёрнах модель со всеми четырьмя изменениями за пять эпох опускала потерю ниже, чем модель 2017 года. Сохранится ли перевес при полном обучении? Возьмём последнюю ступень, где собраны все четыре изменения, и обучим её так же, как свою модель в третьем уроке.

Рецепт повторим до последней буквы: двадцать эпох, расписание 2017 года с 4000 шагов разогрева и веса той эпохи, где потеря на валидации была ниже всего. Намеренно изменена одна архитектура. Начальные веса, правда, тоже другие, но так бывает у любых двух запусков.

```python
FINAL = VARIANTS["+ RoPE"]
FINAL_EPOCHS = 20 if not SMOKE else 1
CHECKPOINT = WORK_DIR / "llama-style.safetensors"

final, final_history = train_model(FINAL, FINAL_EPOCHS, training.paper_schedule,
                                   checkpoint=str(CHECKPOINT))
final.load_state_dict(load_file(CHECKPOINT, device=device))
final.eval()
best = min(record["validation loss"] for record in final_history)
lesson3_loss = training.validation_loss(lesson3, valid_batches, pad_id=PAD, device=device)
print("best validation loss:", round(best, 3))
print("lesson 3's model:", round(lesson3_loss, 3))
```

<pre class="tfs-printed" markdown="0"><code>best validation loss: 1.028
lesson 3&#x27;s model: 1.063</code></pre>

Потеря опустилась ниже, чем у модели третьего урока, а данные, бюджет и рецепт те же.

Теперь пусть обе модели переведут всю тестовую часть. Переводы ищем лучевым поиском третьего урока (четыре луча), оцениваем всеми тремя метриками, а разности проверяем парным бутстрэпом:

```python
sentences = list(dict.fromkeys(test.en))
outputs = {
    "lesson 3": dict(zip(sentences, decoding.beam_search(lesson3, tokenizer, sentences))),
    "this lesson": dict(zip(sentences, decoding.beam_search(final, tokenizer, sentences))),
}
rows = []
for name, translations in outputs.items():
    test[name] = test.en.map(translations)
    test[f"COMET {name}"] = comet.score(test.en, test[name], test.ru)
    rows.append(
        {
            "model": name,
            "BLEU": sacrebleu.corpus_bleu(list(test[name]), [list(test.ru)]).score,
            "chrF": sacrebleu.corpus_chrf(list(test[name]), [list(test.ru)]).score,
            "COMET": test[f"COMET {name}"].mean(),
        }
    )
table(pd.DataFrame(rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40.840</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">59.267</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.875</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">this lesson</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41.540</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">59.896</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.883</td></tr></tbody></table></div>

```python
rng = np.random.default_rng(SEED)
a = test["COMET this lesson"].to_numpy()
b = test["COMET lesson 3"].to_numpy()
differences = []
for _ in range(1_000):
    rows_drawn = rng.integers(0, len(test), size=len(test))
    differences.append(a[rows_drawn].mean() - b[rows_drawn].mean())
low, high = np.percentile(differences, [2.5, 97.5])
print(f"COMET, this lesson − lesson 3: {np.mean(differences):+.4f}")
print(f"95% of the draws between {low:+.4f} and {high:+.4f}")
```

<pre class="tfs-printed" markdown="0"><code>COMET, this lesson − lesson 3: +0.0073
95% of the draws between +0.0063 and +0.0083</code></pre>

Новая модель впереди по всем метрикам и во всех наборах бутстрэпа. Но мы уже знаем, чего бутстрэп не видит (раздел 10): за моделью третьего урока стоит всего один запуск архитектуры 2017 года, а другой дал бы другие числа. Среди запусков с другими зёрнами есть и полные, на двадцать эпох, по два на каждую архитектуру. Они сделаны кодом этого урока и оценены так же:

```python
rows = [{"model": "lesson 3", "design": "2017", "validation loss": lesson3_loss,
         "COMET": test["COMET lesson 3"].mean()},
        {"model": "this lesson", "design": "all four changes", "validation loss": best,
         "COMET": test["COMET this lesson"].mean()}]
for _, run in seed_runs[seed_runs.epochs == 20].iterrows():
    rows.append({"model": f"seed {run.seed}", "design": design(run.setup),
                 "validation loss": run["validation loss"], "COMET": run.COMET})
table(pd.DataFrame(rows).sort_values(["design", "COMET"]), digits=4)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">design</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">validation loss</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2017</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.0634</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8753</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">seed 44</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2017</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.0421</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8784</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">seed 43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2017</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.0378</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8793</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">seed 43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all four changes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.0333</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8818</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">this lesson</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all four changes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.0283</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8827</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">seed 44</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all four changes</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.0271</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8827</td></tr></tbody></table></div>

```python
path = hf_hub_download(SEED_RUNS, "data/test.parquet", repo_type="dataset")
per_sentence = pd.read_parquet(path)
per_sentence = per_sentence.loc[test.index]  # the same pairs, in the order of our test set
assert (per_sentence.en.to_numpy() == test.en.to_numpy()).all()
a = test["COMET this lesson"].to_numpy()
for name in ["2017 s43, 20 epochs", "2017 s44, 20 epochs"]:
    b = per_sentence[f"COMET {name}"].to_numpy()
    rng = np.random.default_rng(SEED)
    differences = []
    for _ in range(1_000):
        rows_drawn = rng.integers(0, len(test), size=len(test))
        differences.append(a[rows_drawn].mean() - b[rows_drawn].mean())
    low, high = np.percentile(differences, [2.5, 97.5])
    seed = name.removesuffix(", 20 epochs")
    print(f"this lesson − {seed}: {np.mean(differences):+.4f}, "
          f"95% of the draws between {low:+.4f} and {high:+.4f}")
```

<pre class="tfs-printed" markdown="0"><code>this lesson − 2017 s43: +0.0034, 95% of the draws between +0.0024 and +0.0044
this lesson − 2017 s44: +0.0042, 95% of the draws between +0.0033 and +0.0052</code></pre>

После двадцати эпох запуски с разными зёрнами расходятся гораздо меньше, чем после пяти: три запуска новой модели уложились в одну тысячную COMET. А модель третьего урока оказалась худшей из трёх моделей 2017 года, так что часть разрыва, который мы видели выше, объясняется её невезением.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Рядом с моделями 2017 года, обученными кодом этого урока, выигрыш меньше, но никуда не делся: каждая новая модель выше любой старой. Вот сколько на самом деле даёт архитектура, когда данные остаются прежними: несколько тысячных COMET, малую долю того, что отделяет нас от opus-mt-en-ru.
</div>

Четвёртый урок показал, на чём ломается модель третьего: на длинных предложениях. Продержится ли новая дольше?

```python
encoded = tokenizer.encode_batch(list(test.en))
test["English tokens"] = [len(encoding.ids) for encoding in encoded]
edges = [0, 5, 8, 11, 15, 20, 30, 1000]
test["length"] = pd.cut(test["English tokens"], edges)
columns = ["COMET lesson 3", "COMET this lesson"]
by_length = test.groupby("length", observed=True)[columns].mean()

labels = []
for interval in by_length.index:
    if interval.right == edges[-1]:
        labels.append(f"over {interval.left}")
    else:
        labels.append(f"{interval.left + 1}–{interval.right}")
fig, ax = plt.subplots(figsize=(6.4, 3.2))
for column, color in zip(columns, [COLORS["muted"], COLORS["att"]]):
    name = column.removeprefix("COMET ")
    ax.plot(labels, by_length[column], marker="o", color=color, label=name)
ax.set_xlabel("length of the English sentence, tokens")
ax.set_ylabel("COMET, mean")
ax.set_title("Long sentences")
ax.legend()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/05/ru/output-06.png" alt="Чем длиннее предложение, тем заметнее отрыв новой модели. Слева направо растёт длина английского предложения в токенах, снизу вверх — средняя оценка COMET. На самых коротких предложениях у обеих моделей больше 0,9, а на предложениях длиннее 30 токенов у новой около 0,45 против 0,41 у прежней" loading="lazy">

Выигрыш распределён неровно. На коротких предложениях модели равны, а чем предложение длиннее, тем дальше вперёд уходит новая, а на длинных-то прежняя и ломалась. После тридцати токенов не выдерживает и новая, только сдаёт она позже и рассыпается не так сильно.

Вот как обе модели переводят знакомые предложения из третьего урока:

```python
PROBES = [
    "The researcher said she was exhausted.",
    "The teacher said she was tired.",
    "Tom forgot to lock the door.",
    "We're up to our ears in debt.",
    "Australia is now considering removing humpback whales from the endangered "
    "species list because of their growing numbers.",
]
rows = []
for sentence in PROBES:
    rows.append({"English": sentence,
                 "lesson 3": decoding.beam_search(lesson3, tokenizer, [sentence])[0],
                 "this lesson": decoding.beam_search(final, tokenizer, [sentence])[0]})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">lesson 3</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">this lesson</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The researcher said she was exhausted.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователи сказали, что она измотанная.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователь сказал, что она истощена.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The teacher said she was tired.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Учитель сказал, что она устала.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Учитель сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom forgot to lock the door.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том забыл запереть дверь.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том забыл запереть дверь.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">We&#x27;re up to our ears in debt.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы по уши в долгах.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы по уши в долгах.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Australia is now considering removing humpback whales from the endangered species list because of their growing numbers.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Австралия сейчас рассматривает колосс-похимирные шапки с корпуса из-за того, что у неё реализа того, чтобы выбрасывать чисровые чисровые чистые числы из-за того, чтобы вычивать чи</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Теперь Австралия рассматривает путех чисных чисел из-за их растительных чисел.</td></tr></tbody></table></div>

Короткие предложения обе модели почти всегда переводят слово в слово одинаково. В предложении об исследовательнице стало одной ошибкой меньше: прежде исследователей было несколько, теперь он один. Но существительное и глагол по-прежнему стоят в мужском роде, и согласование, ради которого мы разглядывали карты внимания во втором уроке, модели всё ещё не даётся.

Длинное предложение о китах так и осталось бессмыслицей, разве что покороче. Первые слова верны, а дальше модель теряет нить, и вместо китов Австралия рассматривает «путех чисных чисел».

## 13. Сохраняем и публикуем
{: id="13-save-and-publish"}

Новая модель займёт на Hub место рядом с моделью третьего урока, а её код переедет в пакет курса под именем `tfs.modern`: он пригодится в тех уроках, где мы превратим модель в сервис и отправим в продакшен. Класс из пакета обязан давать в точности те же выходы, что и код урока:

```python
from tfs.modern import Seq2Seq as PackageSeq2Seq

packaged = PackageSeq2Seq(FINAL, VOCAB_SIZE, pad_id=PAD).to(device).eval()
packaged.load_state_dict(final.state_dict())
with torch.no_grad():
    difference = (packaged(src_ids, tgt_in) - final(src_ids, tgt_in)).abs().max().item()
assert difference == 0
print("tfs.modern.Seq2Seq gives the same outputs")
```

<pre class="tfs-printed" markdown="0"><code>tfs.modern.Seq2Seq gives the same outputs</code></pre>

```python
MODEL_DIR = WORK_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)
save_file(final.state_dict(), MODEL_DIR / "model.safetensors")
FINAL_CONFIG = {"setup": FINAL, "vocab_size": VOCAB_SIZE, "d_model": 256, "n_heads": 4,
                "d_ff": 1024, "n_layers": 3, "dropout": 0.1, "pad_id": PAD}
(MODEL_DIR / "config.json").write_text(json.dumps(FINAL_CONFIG, indent=2))
print("saved:", sorted(path.name for path in MODEL_DIR.iterdir()))
```

<pre class="tfs-printed" markdown="0"><code>saved: [&#x27;config.json&#x27;, &#x27;model.safetensors&#x27;]</code></pre>

````python
MODEL_CARD = f"""---
license: cc-by-2.0
language: [en, ru]
tags: [translation, transformer, rope, swiglu, rmsnorm]
datasets: [xmarva/tfs-tatoeba-en-ru]
---
# A small English→Russian Transformer with Llama's changes

Built in lesson 5 of the course "Transformers: from scratch to production":
https://github.com/mlsamurai/transformers-from-scratch

- lesson 3's encoder-decoder (3 + 3 layers, d_model 256, 4 heads) and its recipe
- pre-norm with RMSNorm, SwiGLU feed-forward layers, rotary position embeddings
- best validation cross-entropy: {best:.3f}

```python
# pip install git+https://github.com/mlsamurai/transformers-from-scratch
import json

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from tfs.modern import Seq2Seq

repo = "xmarva/tfs-transformer-en-ru-llama"
with open(hf_hub_download(repo, "config.json")) as f:
    config = json.load(f)
model = Seq2Seq(**config)
model.load_state_dict(load_file(hf_hub_download(repo, "model.safetensors")))
```
"""

HUB_USER = os.environ.get("TFS_HUB_USER")
hf_token = env.secret("HF_TOKEN")
if HUB_USER and hf_token and not SMOKE:
    api = HfApi(token=hf_token)
    model_repo = f"{HUB_USER}/tfs-transformer-en-ru-llama"
    api.create_repo(model_repo, exist_ok=True)
    api.upload_folder(folder_path=str(MODEL_DIR), repo_id=model_repo)
    api.upload_file(path_or_fileobj=MODEL_CARD.encode(), path_in_repo="README.md",
                    repo_id=model_repo)
    print("published", model_repo)
else:
    print("not publishing; later lessons download the course's copy:")
    print("xmarva/tfs-transformer-en-ru-llama")
````

<pre class="tfs-printed" markdown="0"><code>not publishing; later lessons download the course&#x27;s copy:
xmarva/tfs-transformer-en-ru-llama</code></pre>

## Источники
{: id="references"}

1. {:#ref-1} Llama Team, AI @ Meta (2024). [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783). <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Narang, S. et al. (2021). [Do Transformer Modifications Transfer Across Implementations and Applications?](https://arxiv.org/abs/2102.11972). EMNLP. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Ainslie, J. et al. (2023). [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245). EMNLP. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Dao, T. et al. (2022). [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135). NeurIPS. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Zhang, B., Sennrich, R. (2019). [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467). NeurIPS. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Shazeer, N. (2020). [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202). <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Su, J. et al. (2021). [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864). <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Vaswani, A. et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS.
9. {:#ref-9} Touvron, H. et al. (2023). [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971). *Нормализация перед подслоем [GPT3], SwiGLU [PaLM], вращательные эмбеддинги [GPTNeo].*
10. {:#ref-10} Xiong, R. et al. (2020). [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745). ICML.
11. {:#ref-11} Wang, Q. et al. (2019). [Learning Deep Transformer Models for Machine Translation](https://aclanthology.org/P19-1176/). ACL.
12. {:#ref-12} Radford, A. et al. (2019). [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). OpenAI. *GPT-2 и pre-norm.*
13. {:#ref-13} Kwon, W. et al. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180). SOSP. *Размер KV-кэша.*
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformers-from-scratch-04-evaluation/">← Урок 4. Как измерить качество машинного перевода</a> <a href="/blog/2026/transformers-from-scratch-06-sweeps/">Урок 6. Подбираем гиперпараметры за час бесплатной видеокарты →</a></p>

{% endraw %}
