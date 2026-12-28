---
layout: post
lang: ru
permalink: /ru/blog/2026/transformers-from-scratch-02-transformer/
title: "Трансформер с нуля на PyTorch"
date: 2025-07-03 11:00:00
last_updated: 2026-11-02
description: "Внимание, маски, головы, позиции и весь трансформер из статьи 2017 года. Пишем его на PyTorch строчка за строчкой и сверяем с настоящими моделями"
tags: [transformers-from-scratch, attention, pytorch, nlp, deep-learning]
categories: machine-learning
thumbnail: /assets/posts/tfs/02/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/tfs/02/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Трансформеры с нуля до продакшена</strong> · урок 2 из 10 · <a href="/teaching/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformers-from-scratch-02-the-transformer">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformers-from-scratch/blob/main/notebooks/colab/02_transformer.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformers-from-scratch">код на GitHub</a></p>

GPT-4o, Llama 3 и DeepSeek-V3 делали в разных компаниях, учили на разных данных, да и по размеру они расходятся на порядки. А в основе у всех одно и то же: один-единственный блок, много раз поставленный сам на себя. Его-то мы и напишем с нуля. Вот четыре настоящие модели в одном масштабе, а рядом, если приглядеться, та, которую вы соберёте на этом уроке:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/02/ru/hero-light.png" width="760" alt="Пять трансформеров в одном масштабе, наш стоит крайним слева. Чем шире столбик, тем длиннее вектор d_model, чем столбик выше, тем больше в модели слоёв; правее нашего opus-mt-en-ru, GPT-2, Llama 3.1 8B и DeepSeek-V3, который занимает треть картинки" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/02/ru/hero-dark.png" width="760" alt="Пять трансформеров в одном масштабе, наш стоит крайним слева. Чем шире столбик, тем длиннее вектор d_model, чем столбик выше, тем больше в модели слоёв; правее нашего opus-mt-en-ru, GPT-2, Llama 3.1 8B и DeepSeek-V3, который занимает треть картинки" loading="lazy">

Блок этот придумали в 2017 году, в статье со знаменитым названием [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762), «Вам нужно только внимание» (Васвани и др.). Чат-боты там ни при чём. Речь шла о переводе с английского на немецкий и французский, и описанная в статье модель, **трансформер**, обошла все системы перевода, опубликованные до неё.

На англо-немецкой паре для этого хватило даже меньшей из двух версий, хотя обучали её всего двенадцать часов на восьми видеокартах.

Перевод удобен и нам: на нём лучше всего видно, зачем блок устроен именно так. Вот предложение, которое пройдёт с нами весь курс:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/02/ru/agreement-light.png" width="540" alt="Одно английское she отвечает сразу за три формы женского рода. В переводе предложения The researcher said she was exhausted женский род получают слова «исследовательница», «сказала» и «вымоталась», и все три зависят от she" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/02/ru/agreement-dark.png" width="540" alt="Одно английское she отвечает сразу за три формы женского рода. В переводе предложения The researcher said she was exhausted женский род получают слова «исследовательница», «сказала» и «вымоталась», и все три зависят от she" loading="lazy">

По английским словам *researcher*, *said* и *exhausted* не скажешь, о мужчине речь или о женщине. Русский язык проговаривается трижды: род виден в каждом из трёх слов. Уже для самого первого, *Исследовательница*, переводчику нужно *she*, а оно в английском предложении стоит дальше. От того же *she* зависят окончания слов *сказала* и *вымоталась*.

Первые нейросетевые переводчики читали предложение по одному слову и всё, что могло понадобиться потом, втискивали в один-единственный вектор постоянной длины.

В трансформере каждое слово смотрит прямо на любое другое, как бы далеко то ни стояло. Этот механизм называется **вниманием**, и за урок мы строка за строкой соберём и его, и весь трансформер вокруг него.

**Что мы сделаем**

1. Прочтём чертежи настоящих моделей: GPT-2, Llama 3, DeepSeek-V3 и opus-mt-en-ru, переводчика, с которым нам предстоит потягаться на четвёртом уроке.
2. Напишем внимание по его формуле, выясним, зачем в ней делят на $$\sqrt{d_k}$$, и сверим результат с готовой функцией PyTorch.
3. Достроим всё, что превращает внимание в трансформер: маски, несколько голов, порядок слов, полносвязные слои, остаточные связи и нормализацию.
4. Соберём модель 2017 года целиком, с энкодером и декодером, и устроим ей два испытания. Потеря до обучения должна совпасть с формулой (не сразу, сперва придётся понять, чем модель занята). А батч предложений, то есть пачку, которую модель обрабатывает за один раз, она должна суметь выучить наизусть.

**Что понадобится**: токенизатор и данные из первого урока, ноутбук скачает их сам. Полезно немного знать PyTorch (тензоры, `nn.Module`), но каждый шаг я объясняю. Видеокарта не нужна: на обычном процессоре ноутбук выполняется за несколько минут.

## Подготовка
{: id="setup"}

Маленький вспомогательный пакет `tfs` рисует графики и плашки с токенами, а ещё знает, где запущен ноутбук: в Kaggle, в Colab или у вас на компьютере. Ничего важного он не прячет, всё, чему учит урок, написано в самом ноутбуке.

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
import json
import math
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from tfs.viz import bars, heatmap
from tokenizers import Tokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)
```

<pre class="tfs-printed" markdown="0"><code>device: cpu</code></pre>

На первом уроке мы выложили на Hugging Face Hub токенизатор и данные, разделённые на части. Сейчас пригодится токенизатор, а для нескольких опытов ещё и валидационные предложения:

```python
tokenizer_path = hf_hub_download("xmarva/tfs-bpe-en-ru-16k", "tokenizer.json")
tokenizer = Tokenizer.from_file(tokenizer_path)

valid_path = hf_hub_download(
    "xmarva/tfs-tatoeba-en-ru", "data/validation.parquet", repo_type="dataset"
)
valid = pd.read_parquet(valid_path)

VOCAB_SIZE = tokenizer.get_vocab_size()
PAD = tokenizer.token_to_id("<pad>")
BOS = tokenizer.token_to_id("<bos>")
EOS = tokenizer.token_to_id("<eos>")
print("vocabulary:", VOCAB_SIZE, "validation pairs:", len(valid))
```

<pre class="tfs-printed" markdown="0"><code>vocabulary: 16000 validation pairs: 10370</code></pre>

## 1. Чертежи настоящих моделей
{: id="1-the-blueprints-of-real-models"}

К каждой модели на Hub приложен `config.json`, файл размером в килобайт-другой, где описана её форма. По этому описанию библиотека строит сеть, а уже потом загружает в неё веса. Скачаем четыре таких файла:

```python
BLUEPRINTS = {
    "GPT-2 (2019)": "openai-community/gpt2",
    "opus-mt-en-ru (2020)": "Helsinki-NLP/opus-mt-en-ru",
    "Llama 3.1 8B (2024)": "unsloth/Meta-Llama-3.1-8B",
    "DeepSeek-V3 (2024)": "deepseek-ai/DeepSeek-V3",
}

configs = {}
for name, repo in BLUEPRINTS.items():
    with open(hf_hub_download(repo, "config.json")) as f:
        configs[name] = json.load(f)

gpt2_config = configs["GPT-2 (2019)"]
for key in ["n_layer", "n_embd", "n_head", "vocab_size", "n_positions"]:
    print(key, "=", gpt2_config[key])
```

<pre class="tfs-printed" markdown="0"><code>n_layer = 12
n_embd = 768
n_head = 12
vocab_size = 50257
n_positions = 1024</code></pre>

Имена каждая лаборатория придумывает сама: `n_embd` у GPT-2, `hidden_size` у Llama и `d_model` у Marian означают одно и то же. (На Marian, наборе программ для машинного перевода, сделана модель opus-mt-en-ru.) Две небольшие функции сведут всё в одну таблицу с обозначениями нашего курса. Функция `blueprint` отыщет в конфигурации каждое число, под каким бы именем оно там ни пряталось, а `row` составит из этих чисел строку таблицы.

```python
def row(model, layers, d_model, heads, d_ff, vocabulary, note=""):
    return {
        "model": model,
        "layers": layers,
        "d_model": d_model,
        "heads": heads,
        "d_ff": d_ff,
        "vocabulary": vocabulary,
        "note": note,
    }


def first_key(config, keys):
    for key in keys:
        if config.get(key) is not None:
            return config[key]
    return None


def blueprint(name, config):
    d_model = first_key(config, ["hidden_size", "d_model", "n_embd"])
    heads = first_key(config, ["num_attention_heads", "encoder_attention_heads", "n_head"])

    if "encoder_layers" in config:  # an encoder-decoder model has two stacks
        layers = f'{config["encoder_layers"]} + {config["decoder_layers"]}'
    else:
        layers = str(first_key(config, ["num_hidden_layers", "n_layer"]))

    d_ff = first_key(config, ["intermediate_size", "encoder_ffn_dim", "n_inner"])
    if d_ff is None:
        d_ff = 4 * d_model  # GPT-2 leaves it out; its default is four times d_model

    note = ""
    if "n_routed_experts" in config:
        n_experts, used = config["n_routed_experts"], config["num_experts_per_tok"]
        note = f"{n_experts} experts, {used} used per token"

    return row(name, layers, d_model, heads, d_ff, config["vocab_size"], note)
```

Нашей модели тоже полагается строка. Её настройки записаны прямо здесь, рядом с таблицей, где их сравнят с чужими, а `D_MODEL` — та самая ширина, по которой на первом уроке мы прикидывали цену таблицы эмбеддингов. Первую строку занимает базовая модель 2017 года, числа для неё переписаны из таблицы 3 исходной статьи.

```python
D_MODEL = 256
N_HEADS = 4
D_FF = 1024
N_LAYERS = 3  # in the encoder, and as many in the decoder
DROPOUT = 0.1

rows = [row("Transformer, base (2017)", "6 + 6", 512, 8, 2048, 37_000, "from the paper")]
for name, config in configs.items():
    rows.append(blueprint(name, config))
ours = f"{N_LAYERS} + {N_LAYERS}"
rows.append(row("Ours (this lesson)", ours, D_MODEL, N_HEADS, D_FF, VOCAB_SIZE))

table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">layers</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">d_model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">heads</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">d_ff</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">vocabulary</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">note</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Transformer, base (2017)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">6 + 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">37,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">from the paper</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">GPT-2 (2019)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">768</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3,072</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50,257</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">opus-mt-en-ru (2020)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">6 + 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">62,518</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Llama 3.1 8B (2024)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14,336</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128,256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DeepSeek-V3 (2024)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">61</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7,168</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">18,432</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">129,280</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">256 experts, 8 used per token</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ours (this lesson)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3 + 3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"></td></tr></tbody></table></div>

Читать эту таблицу удобнее по столбцам.

- **layers**, слои: сколько блоков поставлено друг на друга. У переводчиков (модели 2017 года, opus-mt-en-ru и нашей) таких стопок две: **энкодер** читает исходное предложение, **декодер** пишет перевод. GPT-2, Llama и DeepSeek обошлись одним декодером. Они продолжают начатый текст, и оригинала, который надо сначала прочесть, у них нет.
- **d_model**: длина вектора, которым каждый токен представлен на всём пути через модель.
- **heads** и **d_ff**: число голов внимания и ширина полносвязного слоя. До них мы ещё дойдём.
- **note**, примечание: в DeepSeek-V3 большинство полносвязных слоёв уступило место *смеси экспертов*. В ней таких слоёв множество, но каждому токену служат лишь несколько. О подобных перестройках расскажет пятый урок, а скелет у модели прежний.

Сравните две строки. opus-mt-en-ru, которую мы попробуем обойти, в точности повторяет форму базовой модели 2017 года. За три года прогресса в переводе сменились данные и приёмы обучения, а чертёж никто не тронул. Наша модель сделана по нему же, только вдвое меньше во всех измерениях, и потому на третьем уроке её удастся обучить на бесплатной видеокарте.

## 2. План стройки
{: id="2-the-plan"}

Вот вся модель целиком. Вчитываться в каждый прямоугольник пока не нужно: до конца урока мы соберём их один за другим, снизу вверх, и под конец вернёмся к этой картинке.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/02/ru/architecture-light.png" width="760" alt="Трансформер 2017 года, уменьшенный до нашего размера. Слева энкодер: английские токены проходят через самовнимание и полносвязные слои. Справа декодер: самовнимание с маской, перекрёстное внимание и полносвязные слои, из которых выходят русские токены. Наверху общая матрица эмбеддингов превращает выход декодера в оценки всех токенов словаря" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/02/ru/architecture-dark.png" width="760" alt="Трансформер 2017 года, уменьшенный до нашего размера. Слева энкодер: английские токены проходят через самовнимание и полносвязные слои. Справа декодер: самовнимание с маской, перекрёстное внимание и полносвязные слои, из которых выходят русские токены. Наверху общая матрица эмбеддингов превращает выход декодера в оценки всех токенов словаря" loading="lazy">

**Энкодер** (бирюзовый) читает английское предложение. Каждый токен превращается в вектор, получает сигнал о своей позиции и проходит через $$N$$ слоёв. В каждом слое две части: в *самовнимании* токены смотрят друг на друга, а *полносвязная сеть* обрабатывает каждый токен в одиночку.

**Декодер** (малиновый) пишет русское предложение по одному токену. В его слоях есть ещё одна часть, *перекрёстное внимание*. Через неё он читает то, что насчитал энкодер, так называемую **память**.

На самом верху снова работает матрица эмбеддингов. Внизу она превращала токены в векторы, а здесь превращает вектор в оценки, по одной на каждый токен словаря. Токен с самой высокой оценкой и есть догадка модели о том, что идёт дальше.

## 3. От токенов к векторам
{: id="3-from-tokens-to-vectors"}

Считать с номерами токенов модель не может. Номер 5000 ни в каком разумном смысле не «больше» номера 50, и соседи по номерам друг другу не родня. Поэтому вместо номера каждый токен получает вектор из `D_MODEL` чисел, строку **матрицы эмбеддингов** $$E \in \mathbb{R}^{\lvert\mathcal{V}\rvert \times d_{\text{model}}}$$, в которой на каждый токен словаря отведено по строке.

Поначалу в строках стоят случайные числа. Обучение их понемногу сдвигает, и у токенов, которые употребляются похоже, похожими становятся и векторы. Так модель может со временем признать родню в словах *сказал* и *сказала*, хотя для неё это всего лишь два разных номера.

Вот номера токенов нашего предложения, они же номера строк в $$E$$:

```python
EN_EXAMPLE = "The researcher said she was exhausted."
RU_EXAMPLE = "Исследовательница сказала, что вымоталась."

encoding = tokenizer.encode(EN_EXAMPLE)
src_ids = torch.tensor([encoding.ids])  # a batch of one sentence: shape (1, T)
token_chips([encoding.tokens], ids=[encoding.ids])
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/02/output-01.png" alt="Наше предложение разрезано на девять токенов. Под каждым токеном стоит его номер в словаре" loading="lazy">

Матрицу $$E$$ хранит `nn.Embedding`, он же достаёт из неё строки. Взять строку по номеру — то же самое, что умножить на $$E$$ one-hot вектор, в котором сплошные нули и одна единица на месте этого номера. Потому эмбеддинг и учится, как любой другой слой. Верить на слово необязательно, проверим:

```python
embedding = nn.Embedding(VOCAB_SIZE, D_MODEL)
nn.init.normal_(embedding.weight, mean=0.0, std=D_MODEL**-0.5)

vectors = embedding(src_ids)
print("vectors:", tuple(vectors.shape))  # (B, T, d_model): one vector per token

one_hot = F.one_hot(src_ids, VOCAB_SIZE).float()  # (1, T, |V|)
assert torch.allclose(one_hot @ embedding.weight, vectors)
print("looking up rows = multiplying by one-hot vectors")
```

<pre class="tfs-printed" markdown="0"><code>vectors: (1, 9, 256)
looking up rows = multiplying by one-hot vectors</code></pre>

Обратите внимание, чем матрица заполнена вначале: случайными числами со стандартным отклонением $$d_{\text{model}}^{-1/2}$$, хотя PyTorch по умолчанию берёт другое. Причина отыщется на самом верху модели.

В статье матрица $$E$$ служит дважды: внизу как эмбеддинг, а наверху как выходной слой. Там оценка токена $$j$$ равна скалярному произведению последнего вектора декодера $$\mathbf{h}$$ и строки $$\mathbf{e}_j$$:

$$z_j = \mathbf{h} \cdot \mathbf{e}_j = \sum_{i=1}^{d_{\text{model}}} h_i\, e_{ji}.$$

В последнем векторе $$d_{\text{model}}$$ чисел величиной около 1. Если сложить $$d_{\text{model}}$$ случайных слагаемых, у каждого из которых дисперсия $$1/d_{\text{model}}$$, дисперсия суммы тоже выйдет около 1. Поэтому вначале оценки невелики и мало отличаются друг от друга. Так и надо: кто ничего не знает, тому положено во всём сомневаться. В разделе 11 мы проверим это предсказание и наткнёмся на сюрприз.

А внизу те же мелкие числа встречаются с сигналами о позиции из раздела 8, и эти сигналы доходят до 1. Позиция заглушила бы смысл, поэтому в статье эмбеддинги умножают на $$\sqrt{d_{\text{model}}}$$:

```python
entries = vectors.flatten().detach()  # every number of the sentence's 9 vectors
scaled = entries * math.sqrt(D_MODEL)

bins = np.linspace(-4, 4, 81)
fig, axes = plt.subplots(2, 1, figsize=(6.4, 3.8), sharex=True)
axes[0].hist(entries, bins=bins, color=COLORS["data"])
axes[0].set_title("Rows of E as initialized", fontsize=10)
axes[1].hist(scaled, bins=bins, color=COLORS["data"])
axes[1].axvspan(-1, 1, color=COLORS["att"], alpha=0.12)  # where position signals live
axes[1].set_title("Times √d_model: the size of the position signals (violet)", fontsize=10)
axes[1].set_xlabel("value of an entry")
plt.tight_layout()
plt.show()

print("std of the entries:", round(entries.std().item(), 3))
print("after scaling:     ", round(scaled.std().item(), 3))
```

<img class="tfs-output" src="/assets/posts/tfs/02/ru/output-02.png" alt="Умножение на √d_model доводит эмбеддинги до размаха сигналов о позиции. Вверху элементы строк матрицы E сразу после заполнения, внизу они же после умножения; фиолетовая полоса от −1 до 1 отмечает, где лежат сигналы о позиции" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>std of the entries: 0.064
after scaling:      1.024</code></pre>

## 4. Внимание
{: id="4-attention"}

Внимание похоже на поиск в словаре Python, только мягкий. Словарь находит ключ, который в точности совпал с запросом, и отдаёт его значение. Внимание сравнивает запрос с *каждым* ключом, даёт каждому вес (чем лучше ключ подошёл, тем больше) и возвращает взвешенную смесь всех значений:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/02/ru/lookup-light.png" width="760" alt="Словарь Python отдаёт одно значение, внимание смешивает все. Словарь ищет единственный ключ, в точности совпавший с запросом; внимание сравнивает вектор запроса с вектором каждого ключа, превращает оценки в веса 0,14; 0,28 и 0,58 и складывает значения с этими весами" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/02/ru/lookup-dark.png" width="760" alt="Словарь Python отдаёт одно значение, внимание смешивает все. Словарь ищет единственный ключ, в точности совпавший с запросом; внимание сравнивает вектор запроса с вектором каждого ключа, превращает оценки в веса 0,14; 0,28 и 0,58 и складывает значения с этими весами" loading="lazy">

Мягкости внимание обязано и тем, что его вообще можно обучать. Словарь либо нашёл ключ, либо нет, и подправлять тут нечего. А веса внимания меняются плавно: чуть сдвинулся вектор, чуть сдвинулись и они. Поэтому обучение может понемногу подталкивать каждый запрос, ключ и значение туда, где перевод становится лучше.

В трансформере каждый токен выступает во всех трёх ролях сразу. Его вектор умножают на три выученные матрицы и получают **запрос** (что токен ищет), **ключ** (по чему его найдут) и **значение** (что он отдаст тем, кто его нашёл):

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/02/ru/qkv-light.png" width="760" alt="Из вектора каждого токена получаются запрос, ключ и значение. Токену отвечает строка матрицы X; её умножают на три выученные матрицы W^Q, W^K и W^V, и выходят строки матриц Q, K и V" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/02/ru/qkv-dark.png" width="760" alt="Из вектора каждого токена получаются запрос, ключ и значение. Токену отвечает строка матрицы X; её умножают на три выученные матрицы W^Q, W^K и W^V, и выходят строки матриц Q, K и V" loading="lazy">

Зачем три вектора вместо одного? Затем, что роли разные. Слово *сказала* ищет подлежащее и его род, а другим предлагает себя как глагол в прошедшем времени. То, что оно передаст нашедшему, не обязано быть похожим ни на первое, ни на второе.

Матрицы у ролей отдельные, поэтому каждую роль модель может оттачивать саму по себе.

Само вычисление укладывается в несколько шагов:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/02/ru/attention-light.png" width="760" alt="Внимание по шагам, от запросов до выхода. Произведение Q на транспонированную K даёт оценки, их делят на корень из d_k, прибавляют маску и построчно превращают функцией softmax в веса, а веса, умноженные на V, дают выход" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/02/ru/attention-dark.png" width="760" alt="Внимание по шагам, от запросов до выхода. Произведение Q на транспонированную K даёт оценки, их делят на корень из d_k, прибавляют маску и построчно превращают функцией softmax в веса, а веса, умноженные на V, дают выход" loading="lazy">

Теперь то же в обозначениях курса, где каждый запрос, ключ и значение занимает строку своей матрицы:

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d_k}} + M\right) V$$

- $$Q$$ размера $$(T_q, d_k)$$ — по одному запросу на каждую позицию, которая спрашивает.
- $$K$$ размера $$(T_k, d_k)$$ и $$V$$ размера $$(T_k, d_v)$$ — по одному ключу и одному значению на каждую позицию, которую можно найти.
- $$Q K^\top$$ размера $$(T_q, T_k)$$ — скалярные произведения всех запросов со всеми ключами разом. Большое произведение означает, что два вектора смотрят в одну сторону, то есть хорошо подходят друг другу.
- $$\sqrt{d_k}$$ удерживает оценки в тех пределах, где softmax ещё хорошо работает. Почему, покажет раздел 5.
- $$M$$ — **маска**: $$0$$ там, где смотреть можно, и $$-\infty$$ там, где нельзя (раздел 6).
- $$\operatorname{softmax}$$ превращает каждую строку оценок в веса. Он берёт от оценок экспоненту, отчего все они становятся положительными, а разрывы между ними растягиваются, и делит каждую на общую сумму, так что строка складывается в 1:
  $$\operatorname{softmax}(\mathbf{s})_i = e^{s_i} / \sum_j e^{s_j}$$.
- Результат размера $$(T_q, d_v)$$ — взвешенное среднее значений для каждого запроса.

Начнём с чисел с той картинки, где внимание стояло рядом со словарём: они так малы, что всё можно проверить на бумаге. Запрос один, ключей три, а значения возьмём one-hot, чтобы на выходе были видны сами веса.

```python
q = torch.tensor([[1.0, 2.0]])  # one query, d_k = 2
k = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])  # three keys
v = torch.eye(3)  # three one-hot values

scores = q @ k.T / math.sqrt(2)
weights = scores.softmax(dim=-1)
print("scores: ", scores)
print("weights:", weights)
print("output: ", weights @ v)
```

<pre class="tfs-printed" markdown="0"><code>scores:  tensor([[0.7071, 1.4142, 2.1213]])
weights: tensor([[0.1400, 0.2840, 0.5760]])
output:  tensor([[0.1400, 0.2840, 0.5760]])</code></pre>

Скалярные произведения равны $$1$$, $$2$$ и $$3$$. Поделённые на $$\sqrt 2$$, они становятся оценками, а softmax превращает оценки в веса с суммой 1. Третий ключ подошёл запросу лучше всех и забрал самую большую долю, но и двум другим кое-что перепало.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Внимание всегда смешивает. Выбрать кого-то одного оно не умеет.
</div>

Функция общего вида повторяет формулу строка в строку. Измерений у её входов может быть сколько угодно (батч предложений, несколько голов), но два последних всегда отведены позициям и элементам вектора. Поэтому транспонирование меняет местами именно их, `-2` и `-1`.

```python
def attention(q, k, v, mask=None):
    d_k = q.shape[-1]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)  # (..., T_q, T_k): all pairs at once
    if mask is not None:
        scores = scores + mask  # -inf where looking is forbidden
    weights = scores.softmax(dim=-1)  # each row sums to 1
    return weights @ v, weights  # (..., T_q, d_v), and the weights for plotting
```

У PyTorch есть собственная реализация, `F.scaled_dot_product_attention`. Считает она то же самое, но быстрее и бережёт память, так что на пятом уроке мы на неё перейдём. А пока сверим с ней нашу на случайных тензорах правдоподобного размера, с маской, которая прячет часть позиций:

```python
q = torch.randn(2, 4, 7, 64)  # (batch, heads, positions, d_k)
k = torch.randn(2, 4, 7, 64)
v = torch.randn(2, 4, 7, 64)
mask = torch.zeros(7, 7)
mask[:, 5:] = float("-inf")  # nobody may look at the last two positions

ours, _ = attention(q, k, v, mask)
theirs = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
assert torch.allclose(ours, theirs, atol=1e-5)
print("same output as torch's scaled_dot_product_attention")
```

<pre class="tfs-printed" markdown="0"><code>same output as torch&#x27;s scaled_dot_product_attention</code></pre>

У этой функции в трансформере две разные работы, смотря откуда взяты запросы, ключи и значения.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/02/ru/self-cross-light.png" width="760" alt="Самовнимание и перекрёстное внимание на токенах нашего предложения. Слева, в энкодере, английские токены служат и запросами, и ключами; справа, в декодере, запросами служат русские токены, а ключами английские" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/02/ru/self-cross-dark.png" width="760" alt="Самовнимание и перекрёстное внимание на токенах нашего предложения. Слева, в энкодере, английские токены служат и запросами, и ключами; справа, в декодере, запросами служат русские токены, а ключами английские" loading="lazy">

В **самовнимании** и запросы, и ключи, и значения берутся из одного предложения. Каждый английский токен смотрит на все английские, и выходит такая версия предложения, где любой токен уже кое-что знает о соседях, ближних и дальних.

В **перекрёстном внимании** запросы приходят с русской стороны, а ключи и значения с английской. В этом месте перевод и читает оригинал. Есть у декодера и собственное самовнимание, по уже написанным русским токенам. Чего ему видеть нельзя, узнаем в разделе 6.

## 5. Зачем делить на $$\sqrt{d_k}$$
{: id="5-why-divide-by-sqrtd_k"}

Пусть элементы запроса $$\mathbf{q}$$ и ключа $$\mathbf{k}$$ независимы, со средним 0 и дисперсией 1. (У настоящей модели это верно лишь приблизительно, но нас занимает только то, как всё растёт вместе с $$d_k$$.) Их скалярное произведение — сумма $$d_k$$ независимых слагаемых, а у независимых слагаемых дисперсии складываются:

$$\operatorname{Var}(\mathbf{q} \cdot \mathbf{k}) = \sum_{i=1}^{d_k} \operatorname{Var}(q_i k_i)
= \sum_{i=1}^{d_k} \mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = d_k.$$

Значит, разброс оценок растёт как $$\sqrt{d_k}$$: чем шире голова, тем крупнее оценки. Softmax берёт от них экспоненту и на крупных оценках отвечает категорично: почти весь вес уходит одному ключу. Обучение от этого глохнет, потому что производная выхода softmax $$p_i$$ по оценке $$s_j$$ равна

$$\frac{\partial p_i}{\partial s_j} = p_i\,(\delta_{ij} - p_j),$$

где $$\delta_{ij}$$ равно 1 при $$i = j$$ и 0 во всех остальных случаях. Когда одно из $$p$$ близко к 1, а прочие к 0, каждое из этих выражений близко к 0. Градиент до оценок больше не доходит, и запросы с ключами перестают учиться. Деление на $$\sqrt{d_k}$$ возвращает дисперсию к 1, какой бы ширины ни была голова.

Проверим оба утверждения. Для пяти значений ширины возьмём по 2000 случайных запросов и к каждому по 16 случайных ключей, измерим дисперсию оценок и посмотрим, какие веса softmax раздаёт ключам с делением и без него. Если 16 весов каждого запроса расставить по убыванию, а потом усреднить по всем запросам, станет видно, как они обычно распределены:

```python
def sorted_weights(scores):
    weights = scores.softmax(dim=-1)  # (queries, 16)
    largest_first = weights.sort(dim=-1, descending=True).values
    return largest_first.mean(dim=0)  # the typical shape over all queries


results = {}
for d_k in [4, 16, 64, 256, 1024]:
    q = torch.randn(2_000, 1, d_k)  # 2 000 random queries
    k = torch.randn(2_000, 16, d_k)  # 16 random keys for each
    scores = (q @ k.transpose(-2, -1)).squeeze(1)  # (2 000, 16)
    results[d_k] = {
        "variance": scores.var().item(),
        "raw": sorted_weights(scores),
        "scaled": sorted_weights(scores / math.sqrt(d_k)),
    }

fig, axes = plt.subplots(2, 3, figsize=(9, 4.2), sharey=True)
for col, d_k in enumerate([4, 64, 1024]):
    for row_index, version in enumerate(["raw", "scaled"]):
        ax = axes[row_index, col]
        ax.bar(range(16), results[d_k][version], color=COLORS["att"])
        ax.set_xticks([])
        label = "raw" if version == "raw" else "÷ √d_k"
        ax.set_title(f"d_k = {d_k}, {label}", fontsize=10)
axes[0, 0].set_ylabel("weight")
axes[1, 0].set_ylabel("weight")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/02/ru/output-03.png" alt="Без деления на √d_k широкая голова отдаёт почти весь вес одному ключу. Вверху веса без деления, внизу с делением, слева направо ширина головы 4, 64 и 1024" loading="lazy">

Без деления (верхний ряд) самая большая оценка забирает тем больше, чем шире голова, пока внимание не выродится в жёсткий выбор. С делением (нижний ряд) столбики выглядят одинаково при любой ширине. То же в числах:

```python
rows = []
for d_k, result in results.items():
    rows.append(
        {
            "d_k": d_k,
            "variance of q·k": result["variance"],
            "top weight, raw": result["raw"][0].item(),
            "top weight, ÷ √d_k": result["scaled"][0].item(),
        }
    )
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">d_k</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">variance of q·k</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">top weight, raw</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">top weight, ÷ √d_k</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.23</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16.35</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">63.05</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">253.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.92</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">998.28</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td></tr></tbody></table></div>

<p class="takeaway" markdown="1">Пока $$d_k$$ растёт от 4 до 1024, дисперсия оценок послушно идёт следом, как мы и вывели, а самый большой вес без деления поднимается с 0,43 до 0,96. С делением он держится между 0,23 и 0,25.</p>

У наших голов $$d_k = 64$$, как и в статье 2017 года.

## 6. Маски, или Куда смотреть нельзя
{: id="6-masks"}

Сама по себе каждая позиция вольна смотреть на любую другую. В двух случаях это приходится запретить.

**Дополнение (padding).** Предложения в батче разной длины, а тензор обязан быть прямоугольным, поэтому короткие дополняют до нужной длины токеном `<pad>`.

К тексту эти заполнители не относятся, и смотреть на них никто не должен. Соберём батч из трёх предложений разной длины:

```python
def pad_batch(sequences):
    longest = max(len(ids) for ids in sequences)
    batch = torch.full((len(sequences), longest), PAD)  # start with all <pad>
    for row_index, ids in enumerate(sequences):
        batch[row_index, : len(ids)] = torch.tensor(ids)  # then each sentence from the left
    return batch


word_counts = valid.en.str.split().str.len()
short_sentence = valid.en[word_counts == 2].iloc[0]
long_sentence = valid.en[word_counts == 10].iloc[0]
sentences = [EN_EXAMPLE, short_sentence, long_sentence]

src = pad_batch([tokenizer.encode(sentence).ids for sentence in sentences])
for ids in src.tolist():
    print(ids)  # the ids the model receives; <pad> is 0
```

<pre class="tfs-printed" markdown="0"><code>[385, 9581, 310, 15272, 683, 713, 378, 10890, 17, 0, 0]
[256, 10, 78, 10890, 17, 0, 0, 0, 0, 0, 0]
[402, 496, 462, 1157, 1894, 265, 389, 4293, 879, 1995, 17]</code></pre>

**Будущее.** Декодер учится сразу на целых русских предложениях (как именно, покажет раздел 10). Но переводит он по одному токену и того, что ещё не написал, видеть не может.

Поэтому и при обучении позиция $$t$$ вправе смотреть только на позиции до $$t$$ включительно. Иначе модель научилась бы списывать следующее слово, вместо того чтобы его предсказывать.

Оба правила записывают в маску $$M$$, которую формула прибавляет к оценкам перед softmax. Где смотреть можно, $$M$$ равна $$0$$ и ничего не меняет. Где нельзя, $$M$$ равна $$-\infty$$, а раз $$e^{-\infty} = 0$$, вес такой позиции после softmax в точности нулевой, и всё целиком делят между собой остальные:

```python
scores = torch.tensor([2.0, 0.5, 1.0, 1.0])
mask = torch.tensor([0.0, 0.0, float("-inf"), float("-inf")])  # the last two are forbidden
print("without the mask:", scores.softmax(dim=0))
print("with the mask:   ", (scores + mask).softmax(dim=0))
```

<pre class="tfs-printed" markdown="0"><code>without the mask: tensor([0.5105, 0.1139, 0.1878, 0.1878])
with the mask:    tensor([0.8176, 0.1824, 0.0000, 0.0000])</code></pre>

Две функции ниже строят ровно такие маски, сразу для целых батчей. Размеры у масок странные, `(B, 1, 1, T)` и `(1, 1, T, T)`, но выбраны они в расчёте на **broadcasting**, умение PyTorch растягивать измерения. Оценки внимания с несколькими головами имеют размер `(B, h, T_q, T_k)`, и всякое измерение размера 1 растянется под них само.

Поэтому одной маски дополнения на предложение хватает всем головам и всем запросам, а одной каузальной (так называют маску, которая закрывает будущее) — всем предложениям и всем головам.

```python
def padding_mask(ids, pad_id):
    mask = torch.zeros(ids.shape, device=ids.device)
    mask[ids == pad_id] = float("-inf")
    return mask[:, None, None, :]  # (B, 1, 1, T)


def causal_mask(length, device=None):
    upper = torch.full((length, length), float("-inf"), device=device).triu(diagonal=1)
    return upper[None, None, :, :]  # (1, 1, T, T): row t may look at columns 0..t
```

Вот маска дополнения нашего батча. На тёмные фиолетовые ключи может смотреть любой запрос, на бледные `<pad>` не может никто.

```python
batch_tokens = []
for ids in src.tolist():
    batch_tokens.append([tokenizer.id_to_token(token_id) for token_id in ids])

allowed = padding_mask(src, PAD)[:, 0, 0, :] == 0  # (3, T): True where looking is allowed
token_chips(
    batch_tokens,
    labels=["sentence 1", "sentence 2", "sentence 3"],
    strong=lambda row_index, col, token: bool(allowed[row_index, col]),
    role="att",
    size=10,
)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/02/ru/output-04.png" alt="Маска дополнения закрывает токены &lt;pad&gt;. В трёх предложениях батча тёмные плашки видны любому запросу, бледные не видны никому" loading="lazy">

А вот каузальная маска русского предложения, по строке на запрос. Строке $$t$$ открыты фиолетовые столбцы, то есть позиции до $$t$$ включительно.

```python
ru_tokens = tokenizer.encode(RU_EXAMPLE).tokens
may_look = causal_mask(len(ru_tokens))[0, 0] == 0  # (T, T): True where looking is allowed

heatmap(
    may_look,
    rows=ru_tokens,
    cols=ru_tokens,
    low="grid",  # masked cells grey
    title="Causal mask: no looking ahead",
    xlabel="keys",
    ylabel="queries",
)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/02/ru/output-05.png" alt="Каузальная маска закрывает будущее. В строках запросы, в столбцах ключи; клетки, на которые смотреть можно, закрашены фиолетовым и складываются в лесенку" loading="lazy">

Проверим обе маски в деле, пока на внимании без проекций и без голов. Запросами, ключами и значениями послужат сами эмбеддинги, уже умноженные на корень, а из масок уберём измерение голов. С маской дополнения короткое предложение внутри батча даёт в точности тот же выход, что и в одиночку, безо всяких заполнителей:

```python
x = embedding(src) * math.sqrt(D_MODEL)  # (3, T, d_model)
no_heads_mask = padding_mask(src, PAD)[:, 0]  # (3, 1, T)
out_batch, _ = attention(x, x, x, no_heads_mask)

alone_ids = torch.tensor([tokenizer.encode(short_sentence).ids])
x_alone = embedding(alone_ids) * math.sqrt(D_MODEL)
out_alone, _ = attention(x_alone, x_alone, x_alone)

n = alone_ids.shape[1]
assert torch.allclose(out_batch[1, :n], out_alone[0], atol=1e-5)
print("padding changes nothing for the real tokens")
```

<pre class="tfs-printed" markdown="0"><code>padding changes nothing for the real tokens</code></pre>

С каузальной маской можно подменить в русском предложении последний токен, и всё, что стоит перед ним, этого не заметит:

```python
ru_ids = torch.tensor([tokenizer.encode(RU_EXAMPLE).ids])
changed_ids = ru_ids.clone()
changed_ids[0, -1] = tokenizer.token_to_id("!")  # replace the final "." with "!"

outputs = []
for ids in [ru_ids, changed_ids]:
    x = embedding(ids) * math.sqrt(D_MODEL)
    out, _ = attention(x, x, x, causal_mask(ids.shape[1])[0])  # (1, T, T) without the heads
    outputs.append(out)

assert torch.allclose(outputs[0][0, :-1], outputs[1][0, :-1])
assert not torch.allclose(outputs[0][0, -1], outputs[1][0, -1])
print("earlier positions can't see the change; the last one can")
```

<pre class="tfs-printed" markdown="0"><code>earlier positions can&#x27;t see the change; the last one can</code></pre>

## 7. Одна голова хорошо, а четыре лучше
{: id="7-several-heads"}

Одно внимание даёт каждой позиции одно взвешенное среднее, то есть распределить вес она может единственным способом. А слову часто нужны сразу несколько видов сведений. Слово *сказала* интересуется и подлежащим с его родом, и временем глагола *said*, и самим словом, которое оно переводит, а лежать всё это может в разных концах предложения.

Ответ авторов статьи называется **многоголовым вниманием** (multi-head attention). Бок о бок работают $$h$$ вниманий, у каждого свои проекции, и каждое может выучиться смотреть по-своему:

$$\operatorname{head}_i = \operatorname{Attention}(X W_i^Q,\ X W_i^K,\ X W_i^V), \qquad
\operatorname{MultiHead}(X) = \operatorname{Concat}(\operatorname{head}_1, \dots, \operatorname{head}_h)\, W^O.$$

- $$X$$ размера $$(T, d_{\text{model}})$$ — векторы позиций.
- $$W_i^Q, W_i^K, W_i^V$$, каждая размера $$(d_{\text{model}}, d_k)$$, — что голова $$i$$ спрашивает, что предлагает и что отдаёт.
- $$W^O$$ размера $$(d_{\text{model}}, d_{\text{model}})$$ смешивает то, что насчитали головы, обратно в один вектор на позицию.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Каждая голова работает в пространстве поменьше, в нём $$d_k = d_{\text{model}} / h$$ элементов, поэтому все головы вместе стоят примерно столько же, сколько одно внимание полной ширины. Модель смотрит на предложение с нескольких сторон, а платит как за одну.
</div>

В коде никто не держит $$h$$ отдельных маленьких матриц. Одна большая проекция считает запросы всех голов сразу, а результат режут на $$h$$ ломтей по $$d_k$$ элементов:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/02/ru/heads-light.png" width="760" alt="Многоголовое внимание режет вектор на ломти, а потом склеивает обратно. 256 чисел каждой позиции делятся на 4 головы по 64, каждая голова считает внимание на своём ломте, результаты склеиваются и смешиваются матрицей W^O" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/02/ru/heads-dark.png" width="760" alt="Многоголовое внимание режет вектор на ломти, а потом склеивает обратно. 256 чисел каждой позиции делятся на 4 головы по 64, каждая голова считает внимание на своём ломте, результаты склеиваются и смешиваются матрицей W^O" loading="lazy">

Вся резка сводится к смене формы тензора, но менее очевидной строки во всей модели нет. Поэтому посмотрим на неё в числах, за которыми легко уследить. Возьмём два токена по восемь элементов, пронумеруем элементы от 0 до 15 и разделим на две головы по четыре.

```python
tiny = torch.arange(16.0).reshape(1, 2, 8)  # (B=1, T=2, d_model=8)
print(tiny)

split = tiny.view(1, 2, 2, 4)  # (B, T, h, d_k): each vector cut into 2 pieces of 4
heads_first = split.transpose(1, 2)  # (B, h, T, d_k): heads become a batch dimension
print(heads_first)
```

<pre class="tfs-printed" markdown="0"><code>tensor([[[ 0.,  1.,  2.,  3.,  4.,  5.,  6.,  7.],
         [ 8.,  9., 10., 11., 12., 13., 14., 15.]]])
tensor([[[[ 0.,  1.,  2.,  3.],
          [ 8.,  9., 10., 11.]],

         [[ 4.,  5.,  6.,  7.],
          [12., 13., 14., 15.]]]])</code></pre>

Голове 0 достались первые четыре элемента каждого токена (0–3 и 8–11), голове 1 — последние четыре.

После `transpose` головы стоят среди измерений батча, и `attention` обрабатывает их все сразу, даже не подозревая, что это головы. Склеивают их теми же действиями в обратном порядке, сначала `transpose`, потом `reshape`. Вот весь класс:

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)  # the queries of all heads at once
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)  # mixes the heads back together
        self.weights = None  # the last attention weights, kept for plotting

    def split_heads(self, x):
        batch, length, _ = x.shape
        x = x.view(batch, length, self.n_heads, self.d_k)  # (B, T, h, d_k)
        return x.transpose(1, 2)  # (B, h, T, d_k)

    def forward(self, x_query, x_key_value, mask=None):
        q = self.split_heads(self.w_q(x_query))
        k = self.split_heads(self.w_k(x_key_value))
        v = self.split_heads(self.w_v(x_key_value))
        out, self.weights = attention(q, k, v, mask)  # (B, h, T, d_k)
        batch, _, length, _ = out.shape
        out = out.transpose(1, 2).reshape(batch, length, -1)  # concatenate: (B, T, d_model)
        return self.w_o(out)
```

Запросы приходят из `x_query`, а ключи и значения из `x_key_value`. Для самовнимания сюда дважды передают одну и ту же последовательность, а для перекрёстного внимания — русскую сторону и память энкодера.

В PyTorch есть готовый `nn.MultiheadAttention`. Три входные проекции он хранит одной матрицей, поэтому скопируем в неё наши веса и сравним выходы:

```python
ours = MultiHeadAttention(D_MODEL, N_HEADS)
theirs = nn.MultiheadAttention(D_MODEL, N_HEADS, batch_first=True)

with torch.no_grad():
    in_weights = [ours.w_q.weight, ours.w_k.weight, ours.w_v.weight]
    in_biases = [ours.w_q.bias, ours.w_k.bias, ours.w_v.bias]
    theirs.in_proj_weight.copy_(torch.cat(in_weights))
    theirs.in_proj_bias.copy_(torch.cat(in_biases))
    theirs.out_proj.weight.copy_(ours.w_o.weight)
    theirs.out_proj.bias.copy_(ours.w_o.bias)

x = torch.randn(2, 9, D_MODEL)
mask = causal_mask(9)
out_ours = ours(x, x, mask)
out_theirs, _ = theirs(x, x, x, attn_mask=mask[0, 0])
assert torch.allclose(out_ours, out_theirs, atol=1e-5)

n_params = sum(p.numel() for p in ours.parameters())
print("same output as nn.MultiheadAttention;", n_params, "parameters = 4 × (d² + d)")
```

<pre class="tfs-printed" markdown="0"><code>same output as nn.MultiheadAttention; 263168 parameters = 4 × (d² + d)</code></pre>

## 8. Порядок слов
{: id="8-word-order"}

У внимания есть слепое пятно: оно понятия не имеет, где что стоит. Каждый выход — взвешенное среднее по позициям, а среднему безразлично, в каком порядке идут слагаемые. Перетасуйте слова предложения, и выходы перетасуются точно так же, а больше ничего не изменится:

```python
x = embedding(src_ids) * math.sqrt(D_MODEL)  # (1, T, d_model)
shuffle = torch.randperm(x.shape[1])

out = ours(x, x)
out_shuffled = ours(x[:, shuffle], x[:, shuffle])
assert torch.allclose(out[:, shuffle], out_shuffled, atol=1e-5)

shuffled_tokens = [encoding.tokens[i] for i in shuffle.tolist()]
token_chips([encoding.tokens, shuffled_tokens], labels=["sentence", "shuffled"])
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/02/ru/output-06.png" alt="Предложение до и после перетасовки токенов. Сверху токены стоят по порядку, снизу те же девять токенов вразнобой" loading="lazy">

Внимание само по себе этих двух рядов не различает. Для переводчика это гибель: *she said the researcher was exhausted* и *the researcher said she was exhausted* сообщают разное, и переводить их надо по-разному. Значит, позицию придётся записать в сам вектор. В статье к нему прибавляют **позиционное кодирование**. Для позиции $$pos$$ и пары элементов $$2i$$ и $$2i+1$$ оно равно

$$PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \qquad
PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right).$$

- $$pos$$ — позиция, $$0, 1, 2, \dots$$
- Каждая пара элементов состоит из синуса и косинуса одной частоты $$\omega_i = 10000^{-2i/d_{\text{model}}}$$. Частоты убывают в геометрической прогрессии от 1 до $$1/10000$$. Первые пары быстро поворачиваются от позиции к позиции, как секундная стрелка часов, а последние за целое предложение едва сдвигаются, как часовая. Все вместе они дают каждой позиции неповторимый узор: так и время узнают по положению всех стрелок сразу.
- Значения лежат между $$-1$$ и $$1$$. Такого же размаха и умноженные эмбеддинги, к которым их прибавляют (раздел 3).

```python
def positional_encoding(max_len, d_model):
    positions = torch.arange(max_len).unsqueeze(1)  # (max_len, 1)
    frequencies = 10_000 ** (-torch.arange(0, d_model, 2) / d_model)  # (d_model / 2,)
    angles = positions * frequencies  # (max_len, d_model / 2)
    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = torch.sin(angles)  # even entries
    pe[:, 1::2] = torch.cos(angles)  # odd entries
    return pe


pe = positional_encoding(256, D_MODEL)
```

Зачем синусы с косинусами, почему не взять просто номер позиции? Ради тождества $$\sin a \sin b + \cos a \cos b = \cos(a - b)$$. Примените его к каждой паре элементов, и скалярное произведение кодов позиций $$p$$ и $$p + k$$ окажется равно

$$PE_p \cdot PE_{p+k} = \sum_i \cos(k\,\omega_i),$$

и зависит эта сумма только от расстояния $$k$$: в начале предложения стоит пара или в конце, ей всё равно. Внимание сравнивает позиции через скалярные произведения, поэтому «слово на две позиции раньше» всюду выглядит для него одинаково. Проверим это с трёх разных начальных позиций:

```python
offsets = range(64)
curves = {}
for start in [0, 20, 100]:
    curves[start] = [(pe[start] @ pe[start + offset]).item() for offset in offsets]

assert np.allclose(curves[0], curves[20], atol=1e-3)
assert np.allclose(curves[0], curves[100], atol=1e-3)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [1.4, 1]})
axes[0].imshow(pe[:64].T, cmap="PuOr", aspect="auto", vmin=-1, vmax=1)
axes[0].set_xlabel("position")
axes[0].set_ylabel("entry of the vector")
axes[0].set_title("Positional encoding: fast hands at the top")
axes[0].grid(False)
styles = {0: "-", 20: "--", 100: ":"}  # the curves overlap; line styles tell them apart
for start, dots in curves.items():
    axes[1].plot(offsets, dots, linestyle=styles[start], label=f"from position {start}")
axes[1].set_xlabel("distance k")
axes[1].set_ylabel("PE(p) · PE(p + k)")
axes[1].set_title("Similarity depends only on distance")
axes[1].legend()
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/02/ru/output-07.png" alt="Сходство двух позиций зависит только от расстояния между ними. Слева каждый столбец показывает вектор одной позиции, быстрые «стрелки» вверху; справа скалярное произведение кодов падает с расстоянием, и кривые от позиций 0, 20 и 100 совпадают" loading="lazy">

Слева каждый столбец — вектор одной позиции. В верхних строках цвета так и мелькают, в нижних почти не меняются. Справа три кривые легли одна на другую, и сходство падает по мере того, как позиции расходятся.

Llama и DeepSeek пользуются потомком этой идеи, вращательными эмбеддингами позиций (rotary position embeddings, RoPE), которые поворачивают векторы прямо внутри внимания. До них дойдёт очередь на пятом уроке.

## 9. Из чего ещё сделан слой
{: id="9-the-rest-of-a-layer"}

В слое трансформера два подслоя, внимание и полносвязная сеть, и завёрнуты они одинаково:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/02/ru/add-norm-light.png" width="760" alt="Обёртка, в которую завёрнут каждый подслой трансформера 2017 года. Вход x проходит через подслой и dropout, остаточная связь прибавляет к результату сам x, а сумма нормализуется: LayerNorm(x + Dropout(Sublayer(x)))" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/02/ru/add-norm-dark.png" width="760" alt="Обёртка, в которую завёрнут каждый подслой трансформера 2017 года. Вход x проходит через подслой и dropout, остаточная связь прибавляет к результату сам x, а сумма нормализуется: LayerNorm(x + Dropout(Sublayer(x)))" loading="lazy">

**Полносвязная сеть.** Внимание переносит сведения между позициями, а полносвязная сеть переваривает то, что каждая позиция собрала. Позиции она обрабатывает порознь, но веса у неё для всех одни:

$$\operatorname{FFN}(\mathbf{x}) = \max(0,\ \mathbf{x} W_1 + \mathbf{b}_1)\, W_2 + \mathbf{b}_2,$$

где $$W_1$$ имеет размер $$(d_{\text{model}}, d_{\text{ff}})$$, а $$W_2$$ размер $$(d_{\text{ff}}, d_{\text{model}})$$. Вектор расширяют вчетверо, пропускают через ReLU, то есть $$\max(0, \cdot)$$, где отрицательные элементы обнуляются, и сужают обратно. На ReLU всё и держится: без неё произведение $$W_1 W_2$$ схлопнулось бы в одну матрицу, и вся сеть свелась бы к умножению на неё.

Судя по исследованиям обученных моделей, эти слои служат чем-то вроде памяти: первая матрица узнаёт в векторе знакомые узоры, а вторая добавляет то, что с ними связано<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Geva, M., Schuster, R., Berant, J., Levy, O. (2021). Transformer Feed-Forward Layers Are Key-Value Memories. EMNLP.">1</a>]</sup>.

```python
class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)  # widen
        self.linear2 = nn.Linear(d_ff, d_model)  # and narrow back

    def forward(self, x):
        return self.linear2(torch.relu(self.linear1(x)))


feed_forward = FeedForward(D_MODEL, D_FF)
print("feed-forward:", sum(p.numel() for p in feed_forward.parameters()), "parameters")
print("attention:   ", sum(p.numel() for p in ours.parameters()), "parameters")
```

<pre class="tfs-printed" markdown="0"><code>feed-forward: 525568 parameters
attention:    263168 parameters</code></pre>

<p class="takeaway" markdown="1">Две трети параметров в слое энкодера приходятся на полносвязную сеть. Прославленному вниманию остаётся всего треть.</p>

**Остаточная связь.** Выход каждого подслоя *прибавляют* к его входу, $$\mathbf{x} + \operatorname{Sublayer}(\mathbf{x})$$<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: He, K., Zhang, X., Ren, S., Sun, J. (2016). Deep Residual Learning for Image Recognition. CVPR.">2</a>]</sup>. Подслою тогда достаточно выучить поправку к тому, что уже есть, а строить весь вектор заново ему не нужно. К тому же при обучении градиент проходит обратно через «+», ничего не теряя, сколько бы слоёв ни стояло друг на друге. Всё вместе удобно представлять себе как **остаточный поток** (residual stream)<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Elhage, N. et al. (2021). A Mathematical Framework for Transformer Circuits. Where the &quot;residual stream&quot; comes from.">3</a>]</sup>. У каждого токена есть вектор, который течёт от эмбеддинга до выхода, а каждый подслой читает из него и подливает в него своё. Среди прочего поток доносит до самого верха входной эмбеддинг, и в разделе 11 это окажется важнее, чем можно подумать.

**Нормализация слоя**<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Ba, J. L., Kiros, J. R., Hinton, G. E. (2016). Layer Normalization.">4</a>]</sup> держит числа в потоке в устойчивых пределах, сколько бы ни добавляли подслои. Каждый вектор она приводит к среднему 0 и дисперсии 1, а затем разрешает модели выбрать собственные масштаб и сдвиг:

$$\operatorname{LayerNorm}(\mathbf{x}) = \boldsymbol{\gamma} \odot \frac{\mathbf{x} - \mu}{\sqrt{\sigma^2 +
\epsilon}} + \boldsymbol{\beta}, \qquad \mu = \frac{1}{d}\sum_i x_i, \quad \sigma^2 = \frac{1}{d}\sum_i (x_i -
\mu)^2.$$

Здесь $$\mu$$ и $$\sigma^2$$ — среднее и дисперсия элементов самого вектора. Масштаб $$\boldsymbol{\gamma}$$ и сдвиг $$\boldsymbol{\beta}$$ тоже векторы, длины $$d_{\text{model}}$$, и модель их выучивает; поначалу первый заполнен единицами, второй нулями. Слагаемое $$\epsilon$$ бережёт от деления на ноль, а $$\odot$$ умножает поэлементно. Напишем это сами и сравним с тем, что есть в PyTorch:

```python
def layer_norm(x, gamma, beta, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    variance = x.var(dim=-1, keepdim=True, unbiased=False)
    return gamma * (x - mean) / torch.sqrt(variance + eps) + beta


norm = nn.LayerNorm(D_MODEL)
x = torch.randn(2, 9, D_MODEL) * 3 + 1  # vectors with mean 1 and standard deviation 3
normalized = layer_norm(x, norm.weight, norm.bias)
assert torch.allclose(normalized, norm(x), atol=1e-5)

before, after = x[0, 0], normalized[0, 0]  # one vector
print("before: mean", round(before.mean().item(), 2), "std", round(before.std().item(), 2))
print("after:  mean", round(after.mean().item(), 2), "std", round(after.std().item(), 2))
print("same as nn.LayerNorm; from here on we use PyTorch's")
```

<pre class="tfs-printed" markdown="0"><code>before: mean 1.22 std 2.85
after:  mean 0.0 std 1.0
same as nn.LayerNorm; from here on we use PyTorch&#x27;s</code></pre>

В статье 2017 года нормализация стоит после сложения, $$\operatorname{LayerNorm}(\mathbf{x} + \operatorname{Sublayer}(\mathbf{x}))$$. На схеме это прямоугольники «сложение и норма». С тех пор в большинстве моделей её переставили и держат перед подслоем, а какая от этого разница, мы измерим на пятом уроке.

**Dropout** стоит на выходе каждого подслоя и на эмбеддингах и работает с вероятностью $$0{,}1$$. При обучении он обнуляет случайные элементы (а остальные увеличивает, чтобы это возместить), и модель не успевает привыкнуть к какому-нибудь одному из них.

## 10. Собираем всё вместе
{: id="10-the-whole-model"}

Слой энкодера состоит из самовнимания и полносвязной сети, и на каждой части обёртка с картинки выше. Метод `forward` читается как формула $$\operatorname{LayerNorm}(\mathbf{x} + \operatorname{Dropout}(
\operatorname{Sublayer}(\mathbf{x})))$$, записанная дважды:

```python
class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, n_heads)
        self.feed_forward = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, src_mask):
        x = self.norm1(x + self.dropout(self.self_attention(x, x, src_mask)))
        x = self.norm2(x + self.dropout(self.feed_forward(x)))
        return x
```

В слой декодера между ними вставлен ещё один подслой, перекрёстное внимание. Запросы для него приходят с русской стороны, а ключи и значения из памяти энкодера. Самовнимание декодера получает каузальную маску. Перекрёстному вниманию достаётся маска дополнения исходного предложения, чтобы ни один русский токен не засматривался на английские заполнители.

```python
class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout):
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, n_heads)
        self.cross_attention = MultiHeadAttention(d_model, n_heads)
        self.feed_forward = FeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.norm1(x + self.dropout(self.self_attention(x, x, tgt_mask)))
        x = self.norm2(x + self.dropout(self.cross_attention(x, memory, src_mask)))
        x = self.norm3(x + self.dropout(self.feed_forward(x)))
        return x
```

Обучают декодер приёмом, который называется **teacher forcing**, буквально «принуждение учителем». Декодер читает правильное русское предложение, сдвинутое на одну позицию вправо: впереди стоит токен `<bos>` («beginning of sentence», начало предложения). На каждой позиции декодер предсказывает следующий токен. Благодаря каузальной маске один проход по предложению учит сразу все позиции, и ни одна не может подглядеть свой ответ.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/02/ru/shift-right-light.png" width="760" alt="Декодер читает правильный перевод и на каждой позиции предсказывает следующий токен. Вход начинается с &lt;bos&gt;, за ним идут русские токены, а ответы сдвинуты на один токен и заканчиваются &lt;eos&gt;" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/02/ru/shift-right-dark.png" width="760" alt="Декодер читает правильный перевод и на каждой позиции предсказывает следующий токен. Вход начинается с &lt;bos&gt;, за ним идут русские токены, а ответы сдвинуты на один токен и заканчиваются &lt;eos&gt;" loading="lazy">

Теперь сложим всё в одну модель. Матрица $$E$$ служит в ней трижды: эмбеддингом для языка оригинала, эмбеддингом для языка перевода (на первом уроке мы построили обоим языкам общий словарь) и выходным слоем. Одна матрица на эмбеддинг и выходной слой экономит параметры, а языковые модели от этого обычно ещё и улучшаются<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Press, O., Wolf, L. (2017). Using the Output Embedding to Improve Language Models. EACL.">5</a>]</sup>.

Кроме `forward`, у класса три метода. `embed` превращает номера в векторы с позициями, `encode` запускает энкодер, а `decode` запускает декодер и возвращает оценки. Раз они отдельные, при переводе энкодер можно вызвать однажды, а декодер столько раз, сколько понадобится.

```python
class Transformer(nn.Module):
    def __init__(
        self, vocab_size, d_model, n_heads, d_ff, n_layers, dropout, pad_id, max_len=256
    ):
        super().__init__()
        self.d_model = d_model
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=d_model**-0.5)
        # the positional encoding is fixed, not trained: a buffer, not a parameter
        self.register_buffer("pe", positional_encoding(max_len, d_model))
        self.encoder = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.decoder = nn.ModuleList(
            [DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.dropout = nn.Dropout(dropout)

    def embed(self, ids):
        x = self.embedding(ids) * math.sqrt(self.d_model) + self.pe[: ids.shape[1]]
        return self.dropout(x)

    def encode(self, src):
        src_mask = padding_mask(src, self.pad_id)
        x = self.embed(src)
        for layer in self.encoder:
            x = layer(x, src_mask)
        return x  # the memory: (B, T_src, d_model)

    def decode(self, tgt, memory, src):
        src_mask = padding_mask(src, self.pad_id)
        tgt_mask = padding_mask(tgt, self.pad_id) + causal_mask(tgt.shape[1], tgt.device)
        x = self.embed(tgt)
        for layer in self.decoder:
            x = layer(x, memory, src_mask, tgt_mask)
        return x @ self.embedding.weight.T  # scores for every token: (B, T_tgt, |V|)

    def forward(self, src, tgt):
        return self.decode(tgt, self.encode(src), src)


model = Transformer(VOCAB_SIZE, D_MODEL, N_HEADS, D_FF, N_LAYERS, DROPOUT, PAD).to(device)
print(sum(p.numel() for p in model.parameters()), "parameters")
```

<pre class="tfs-printed" markdown="0"><code>9625600 parameters</code></pre>

Прежде чем пользоваться моделью, проведём через неё одно предложение вручную, метод за методом, и проследим за размерами. Это та же схема из раздела 2, только теперь по ней идёт настоящее предложение:

```python
src = torch.tensor([tokenizer.encode(EN_EXAMPLE).ids], device=device)
tgt = torch.tensor([[BOS] + tokenizer.encode(RU_EXAMPLE).ids], device=device)

steps = []
model.eval()
with torch.no_grad():
    x = model.embed(src)
    steps.append(("English ids → vectors + positions", tuple(x.shape)))
    for i, layer in enumerate(model.encoder):
        x = layer(x, padding_mask(src, PAD))
        steps.append((f"encoder layer {i + 1}", tuple(x.shape)))
    memory = x

    y = model.embed(tgt)
    steps.append(("Russian ids → vectors + positions", tuple(y.shape)))
    tgt_mask = padding_mask(tgt, PAD) + causal_mask(tgt.shape[1], device)
    for i, layer in enumerate(model.decoder):
        y = layer(y, memory, padding_mask(src, PAD), tgt_mask)
        steps.append((f"decoder layer {i + 1}, reading the memory", tuple(y.shape)))
    scores = y @ model.embedding.weight.T
    steps.append(("× Eᵀ: a score for every token", tuple(scores.shape)))

table(pd.DataFrame(steps, columns=["step", "shape (B, T, ·)"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">step</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">shape (B, T, ·)</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">English ids → vectors + positions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1, 9, 256)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">encoder layer 1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1, 9, 256)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">encoder layer 2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1, 9, 256)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">encoder layer 3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1, 9, 256)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Russian ids → vectors + positions</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1, 13, 256)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">decoder layer 1, reading the memory</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1, 13, 256)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">decoder layer 2, reading the memory</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1, 13, 256)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">decoder layer 3, reading the memory</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1, 13, 256)</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">× Eᵀ: a score for every token</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">(1, 13, 16000)</td></tr></tbody></table></div>

Какую форму слой получил, такую и отдаёт: по вектору из 256 чисел на токен. Энкодер русской стороны вообще не видит, декодер же видит английскую только через память. Лишь на последнем шаге ширина модели остаётся позади, и каждая русская позиция получает по оценке на каждый из шестнадцати тысяч токенов.

Параметров набралось больше девяти миллионов. Где же они живут? Сгруппируем их по частям модели:

```python
parts = collections.Counter()
for name, parameter in model.named_parameters():
    if name.startswith("embedding"):
        part = "embedding E, shared"
    elif "norm" in name:
        part = "layer norms"
    else:
        stack = name.split(".")[0]  # "encoder" or "decoder"
        sub_layer = name.split(".")[2]  # self_attention, cross_attention or feed_forward
        part = stack + ": " + sub_layer.replace("_", "-")
    parts[part] += parameter.numel()

colors = []  # the course's concept colors: amber embedding, teal encoder, rose decoder
for part in parts:
    if part.startswith("embedding"):
        colors.append(COLORS["data"])
    elif part.startswith("encoder"):
        colors.append(COLORS["enc"])
    elif part.startswith("decoder"):
        colors.append(COLORS["dec"])
    else:
        colors.append(COLORS["muted"])

bars(dict(parts), colors=colors, title="Where the parameters live")
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/02/ru/output-08.png" alt="Больше всего параметров в общей матрице эмбеддингов. В ней 4 096 000 чисел, в полносвязных слоях энкодера и декодера по 1 576 704, в каждом из трёх вниманий по 789 504, в нормах 7 680" loading="lazy">

Самая большая часть модели — общая матрица эмбеддингов, потому-то на первом уроке мы и взвешивали, стоит ли каждый лишний токен своей строки. Все эти числа следуют из размеров, так что и сумму можно записать формулой, где $$d = d_{\text{model}}$$:

$$\underbrace{\lvert\mathcal{V}\rvert\, d}_{\text{эмбеддинг}}
+ N\big(\underbrace{4(d^2 + d)}_{\text{внимание}} + \underbrace{2 d d_{\text{ff}} + d_{\text{ff}} + d}_{\text{полносвязная сеть}} + \underbrace{2 \cdot 2d}_{\text{нормы}}\big)
+ N\big(2 \cdot 4(d^2 + d) + 2 d d_{\text{ff}} + d_{\text{ff}} + d + 3 \cdot 2d\big):$$

сначала эмбеддинг, потом $$N$$ слоёв энкодера, а за ними $$N$$ слоёв декодера, где вниманий уже два, а норм три. Во внимании четыре матрицы $$d \times d$$ со смещениями (bias), в полносвязной сети две матрицы $$d \times d_{\text{ff}}$$, тоже со смещениями, а в норме $$\boldsymbol{\gamma}$$ и $$\boldsymbol{\beta}$$.

```python
def count_parameters(vocab_size, d, d_ff, n_layers):
    attention_params = 4 * (d * d + d)
    feed_forward_params = 2 * d * d_ff + d_ff + d
    encoder_layer = attention_params + feed_forward_params + 2 * 2 * d
    decoder_layer = 2 * attention_params + feed_forward_params + 3 * 2 * d
    return vocab_size * d + n_layers * encoder_layer + n_layers * decoder_layer


by_formula = count_parameters(VOCAB_SIZE, D_MODEL, D_FF, N_LAYERS)
assert by_formula == sum(p.numel() for p in model.parameters())
print("the formula matches the model:", by_formula)
```

<pre class="tfs-printed" markdown="0"><code>the formula matches the model: 9625600</code></pre>

## 11. Первый запуск и попугай
{: id="11-a-first-run-and-a-parrot"}

Соберём батч из настоящих пар предложений и запустим модель. Энкодеру достаются номера английских токенов, декодер читает `<bos>` и номера русских, а правильным ответом служат те же русские номера, за которыми стоит `<eos>`, «end of sentence», то есть конец предложения.

```python
def make_batch(pairs):
    src = pad_batch([tokenizer.encode(en).ids for en, _ in pairs])
    tgt_in = pad_batch([[BOS] + tokenizer.encode(ru).ids for _, ru in pairs])
    tgt_out = pad_batch([tokenizer.encode(ru).ids + [EOS] for _, ru in pairs])
    return src.to(device), tgt_in.to(device), tgt_out.to(device)


pairs = list(zip(valid.en[:64], valid.ru[:64]))
src, tgt_in, tgt_out = make_batch(pairs)

model.eval()  # no dropout while we measure
with torch.no_grad():
    logits = model(src, tgt_in)
print("source:", tuple(src.shape))
print("decoder input:", tuple(tgt_in.shape))
print("scores:", tuple(logits.shape))
```

<pre class="tfs-printed" markdown="0"><code>source: (64, 38)
decoder input: (64, 42)
scores: (64, 42, 16000)</code></pre>

Модель будут учить так, чтобы верный следующий токен становился всё вероятнее. Потеря во всём курсе одна, перекрёстная энтропия (cross-entropy): среднее от $$-\log$$ вероятности, которую модель дала верному токену,

$$\mathcal{L}(\theta) = -\frac{1}{m} \sum_{t=1}^{m} \log p_\theta(y_t \mid y_{<t}, \mathbf{x}),$$

где вероятности получаются из оценок через softmax. Если записать потерю на одной позиции прямо через оценки $$z_j$$, выйдет $$\log \sum_j e^{z_j} - z_{\text{верн}}$$, и вычитается здесь оценка верного токена.

Какой потеря будет до обучения, можно предсказать заранее. В разделе 3 мы устроили так, что оценки примерно независимы, со средним 0 и дисперсией $$\sigma^2$$ около 1.

Оценка верного токена тогда в среднем равна 0, а сумма по шестнадцати тысячам токенов близка к своему математическому ожиданию, $$\lvert\mathcal{V}\rvert\,\mathbb{E}[e^{z}] = \lvert\mathcal{V}\rvert\, e^{\sigma^2/2}$$ (таково среднее $$e^z$$, когда $$z$$ распределена нормально). Отсюда

$$\mathcal{L}_{\text{нач}} \approx \log\lvert\mathcal{V}\rvert + \frac{\sigma^2}{2}.$$

Слагаемое $$\log\lvert\mathcal{V}\rvert$$ — это потеря модели, которая даёт всем токенам одинаковую вероятность. Честнее и не поступишь, пока ничему не научился. Измерим:

```python
real = tgt_out != PAD  # positions that hold real target tokens
loss = F.cross_entropy(logits[real], tgt_out[real]).item()
sigma2 = logits[real].var().item()

print("measured loss:     ", round(loss, 3))
print("log|V| + sigma²/2: ", round(math.log(VOCAB_SIZE) + sigma2 / 2, 3))
```

<pre class="tfs-printed" markdown="0"><code>measured loss:      11.603
log|V| + sigma²/2:  10.186</code></pre>

На целую единицу с лишним больше, чем обещала формула. За таким расхождением обычно прячется ошибка в коде, поэтому посмотрим, что же модель предсказывает. Под каждым только что прочитанным токеном стоит тот, которому она дала самую высокую оценку.

```python
predicted = logits.argmax(dim=-1)
same_as_input = (predicted[real] == tgt_in[real]).float().mean().item()
print(f"top prediction = the token the decoder just read: {same_as_input:.1%} of positions")

n = int(real[0].sum())  # the first sentence of the batch
read = [tokenizer.id_to_token(i) for i in tgt_in[0, :n].tolist()]
guessed = [tokenizer.id_to_token(i) for i in predicted[0, :n].tolist()]
token_chips([read, guessed], labels=["reads", "predicts"])
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>top prediction = the token the decoder just read: 100.0% of positions</code></pre>

<img class="tfs-output" src="/assets/posts/tfs/02/ru/output-09.png" alt="Необученная модель повторяет каждый прочитанный токен. В верхней паре рядов то, что декодер читает, в нижней то, что модель предсказывает, и они совпадают полностью" loading="lazy">

Необученная модель оказалась попугаем: на каждой позиции она предсказывает токен, который только что прочла. Ошибки тут нет, а откуда взялся попугай, станет ясно, если сложить два раздела этого урока. Остаточный поток несёт входной эмбеддинг $$\sqrt{d_{\text{model}}}\,\mathbf{e}_t$$ вверх через все слои, поэтому последний вектор всё ещё отчасти смотрит вдоль $$\mathbf{e}_t$$. А наверху его ждёт та же матрица $$E$$, и оценка токена $$t$$ равна скалярному произведению этого вектора и самого $$\mathbf{e}_t$$.

<p class="flow"><span>остаточный поток несёт эмбеддинг вверх</span><span>выходной слой и есть та же матрица</span><span>побеждает только что прочитанный токен</span></p>

Вот все шестнадцать тысяч оценок на одной позиции:

```python
position = 3  # the fourth position of the first sentence
scores_here = logits[0, position].cpu()
just_read = tgt_in[0, position].item()

fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.hist(scores_here, bins=80, color=COLORS["muted"])
ax.set_yscale("log")
ax.axvline(scores_here[just_read], color=COLORS["data"], linewidth=2)
label_height = ax.get_ylim()[1] / 4
ax.text(scores_here[just_read], label_height, " " + tokenizer.id_to_token(just_read))
ax.set_xlabel("score")
ax.set_ylabel("tokens")
ax.set_title("One score far from all the others: the token just read")
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/02/ru/output-10.png" alt="Оценка только что прочитанного токена ушла далеко от всех остальных. Почти все шестнадцать тысяч оценок собрались между −4 и 4, а оценка токена ▁большая, отмеченная вертикальной линией, больше 10" loading="lazy">

Вся толпа оценок сгрудилась вокруг 0, как и было задумано в разделе 3, и лишь один токен, только что прочитанный, стоит далеко справа. Измерим это по всему батчу:

```python
is_just_read = F.one_hot(tgt_in, VOCAB_SIZE).bool()  # (B, T, |V|): True at the token read
own_scores = logits[is_just_read & real.unsqueeze(-1)]
print("score of the token just read, on average:", round(own_scores.mean().item(), 2))
print("spread of all scores, std:", round(logits[real].std().item(), 2))
```

<pre class="tfs-printed" markdown="0"><code>score of the token just read, on average: 10.98
spread of all scores, std: 1.01</code></pre>

Вот эта единственная оценка из шестнадцати тысяч, намного выше всех прочих, и задирает $$\log\sum_j e^{z_j}$$.

Уберём её на каждой позиции, словно такого токена в словаре нет, и проверим две части потери по отдельности: логарифм суммы, для которого формула теперь предсказывает $$\log(\lvert\mathcal{V}\rvert - 1) + \sigma^2/2$$, и оценку верного токена, которую она считает в среднем равной 0.

```python
# drop the score of the token just read; skip the rare positions whose answer is that token
without_own = logits.masked_fill(is_just_read, float("-inf"))
keep = real & (tgt_in != tgt_out)

others = without_own[keep]  # (positions, |V|)
log_sum = torch.logsumexp(others, dim=-1).mean().item()
rows_index = torch.arange(len(others))
right_score = others[rows_index, tgt_out[keep]].mean().item()  # each row's right token
sigma2_others = others[torch.isfinite(others)].var().item()
expected = math.log(VOCAB_SIZE - 1) + sigma2_others / 2

print("log of the sum, measured:   ", round(log_sum, 4))
print("log(|V| - 1) + sigma²/2:    ", round(expected, 4))
print("score of the right token:   ", round(right_score, 3))
assert abs(log_sum - expected) < 0.02
```

<pre class="tfs-printed" markdown="0"><code>log of the sum, measured:    10.1796
log(|V| - 1) + sigma²/2:     10.1818
score of the right token:    -0.204</code></pre>

Теперь формула верна до второго знака после запятой. Оценка верного токена близка к 0, но не в точности равна ему. При другом случайном заполнении она окажется чуть выше или чуть ниже, а вместе с ней сдвинется и потеря.

Главный виновник расхождения — попугай. Впрочем, первые же шаги обучения отбивают у модели эту привычку, потому что почти всюду она ошибочна: в переводе один и тот же токен редко стоит дважды подряд.

## 12. Способна ли модель учиться?
{: id="12-can-it-learn"}

На обучение уйдёт час работы видеокарты (этим мы займёмся на третьем уроке). Прежде чем его тратить, убедимся, что учиться модель вообще может.

<div class="callout" markdown="1">
<p class="callout-label">На практике</p>

Дешевле всего проверить это так: заставить модель вызубрить горстку пар предложений. Если ей не даются наизусть даже шестнадцать пар, где-то сидит ошибка. [Карпаты (2019)](https://karpathy.github.io/2019/04/25/recipe/) называет этот шаг «overfit one batch», то есть «переобучитесь на одном батче».
</div>

Пары, правда, годятся не любые. На первом уроке мы держали связанные пары вместе, целыми группами, поэтому в валидационных данных у некоторых английских предложений по нескольку переводов. Вызубрить два ответа на один вопрос не может никто, так что возьмём по одной паре на английское предложение и добавим наше собственное.

Цикл обучения у нас самый простой, какой только бывает. На третьем уроке мы разберём каждую его часть и добавим те, без которых не обходится настоящее обучение.

```python
distinct = valid.drop_duplicates("en")
lesson_pairs = [(EN_EXAMPLE, RU_EXAMPLE)] + list(zip(distinct.en[:15], distinct.ru[:15]))
src, tgt_in, tgt_out = make_batch(lesson_pairs)

model.train()  # dropout on, as in real training
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

losses = []
start = time.perf_counter()
for _ in range(200):
    logits = model(src, tgt_in)
    flat_logits = logits.reshape(-1, VOCAB_SIZE)  # every position of every sentence
    loss = F.cross_entropy(flat_logits, tgt_out.reshape(-1), ignore_index=PAD)
    optimizer.zero_grad()  # forget the previous step's gradients
    loss.backward()  # compute new ones, through every layer
    optimizer.step()  # move every parameter a little against its gradient
    losses.append(loss.item())

seconds = round(time.perf_counter() - start, 1)
print(len(losses), "steps in", seconds, "s")
print("loss:", round(losses[0], 2), "->", round(losses[-1], 4))
```

<pre class="tfs-printed" markdown="0"><code>200 steps in 12.9 s
loss: 11.05 -&gt; 0.0017</code></pre>

```python
fig, ax = plt.subplots()
ax.plot(losses, color=COLORS["enc"])
ax.axhline(math.log(VOCAB_SIZE), color=COLORS["muted"], linestyle=(0, (3, 3)), linewidth=1)
ax.text(len(losses) - 1, math.log(VOCAB_SIZE) + 0.3, "log|V|", ha="right")
ax.set_xlabel("step")
ax.set_ylabel("loss")
ax.set_title("Sixteen pairs, learned by heart")
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/02/ru/output-11.png" alt="Шестнадцать пар модель выучила наизусть. За 200 шагов потеря упала с 11 почти до нуля, а пунктиром отмечен уровень log|V|" loading="lazy">

Переводит модель по одному токену. Английское предложение кодируется один раз, а дальше декодеру снова и снова показывают всё, что уже написано, и дописывают самый вероятный токен, пока он не предскажет `<eos>`. Это **жадное декодирование**. Жадность, как водится, до лучшего не доводит, и на третьем уроке мы увидим почему, а заодно научимся декодировать лучше.

```python
def translate_greedy(model, sentence, max_tokens=60):
    model.eval()
    src = torch.tensor([tokenizer.encode(sentence).ids], device=device)
    written = [BOS]
    with torch.no_grad():
        memory = model.encode(src)  # the English side, once
        for _ in range(max_tokens):
            tgt = torch.tensor([written], device=device)
            scores = model.decode(tgt, memory, src)[0, -1]  # scores for the next token
            next_id = scores.argmax().item()
            if next_id == EOS:
                break
            written.append(next_id)
    return tokenizer.decode(written[1:])


rows = []
for en, ru in lesson_pairs:
    output = translate_greedy(model, en)
    rows.append({"English": en, "model's Russian": output, "exact": output == ru})
memorized = pd.DataFrame(rows)
print(memorized.exact.sum(), "of", len(memorized), "translations reproduced exactly")
assert memorized.exact.all()
table(memorized.head(6))
```

<pre class="tfs-printed" markdown="0"><code>16 of 16 translations reproduced exactly</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model&#x27;s Russian</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">exact</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The researcher said she was exhausted.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследовательница сказала, что вымоталась.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">You are not old enough to go swimming by yourself.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты недостаточно большая, чтобы идти плавать одной.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">You are made to be a poet.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты прирождённый поэт.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">You are the next in line for promotion.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Вы — следующий в очереди на повышение.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">You are the master of your own destiny.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты хозяин своей собственной судьбы.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">You are wearing your socks inside out.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У тебя носки наизнанку.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td></tr></tbody></table></div>

Все пары вернулись слово в слово, и наше предложение тоже, со всеми тремя формами женского рода. Радоваться рано: модель вызубрила ответы, а переводить то, чего не видела, не научилась. Выдаёт её внимание.

Вот перекрёстное внимание последнего слоя декодера, пока он пишет наше предложение, усреднённое по четырём головам. Каждая строка отведена русскому токену, а клетки в ней показывают, сколько он взял от каждого английского.

```python
src = torch.tensor([tokenizer.encode(EN_EXAMPLE).ids], device=device)
tgt = torch.tensor([[BOS] + tokenizer.encode(RU_EXAMPLE).ids], device=device)
with torch.no_grad():
    model(src, tgt)  # the attention modules keep their last weights

cross = model.decoder[-1].cross_attention.weights[0].mean(dim=0).cpu()  # (T_ru, T_en)
en_tokens = tokenizer.encode(EN_EXAMPLE).tokens
ru_read = ["<bos>"] + tokenizer.encode(RU_EXAMPLE).tokens

heatmap(
    cross,
    rows=ru_read,
    cols=en_tokens,
    vmax=1,
    title="Cross-attention after memorizing: nearly flat",
    xlabel="English (keys)",
    ylabel="Russian (queries)",
)
plt.show()

print("uniform weight over the English tokens:", round(1 / len(en_tokens), 3))
print("largest weight in the map:", round(cross.max().item(), 3))
```

<img class="tfs-output" src="/assets/posts/tfs/02/ru/output-12.png" alt="После зубрёжки перекрёстное внимание почти ровное. В строках русские токены, в столбцах английские, и почти все клетки одинаково бледные" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>uniform weight over the English tokens: 0.111
largest weight in the map: 0.259</code></pre>

Почти ровно: чуть ли не каждый русский токен размазал своё внимание по английскому предложению одинаковым слоем, как масло по бутерброду. Чтобы вызубрить шестнадцать пар, не нужно знать, какое английское слово переводит русское, модели хватает и того, как каждое предложение выглядит в целом.

На третьем уроке мы обучим её на полумиллионе пар, где такая уловка уже не проходит, и вернёмся к этой картинке, чтобы посмотреть, научилось ли *сказала* глядеть на *she*.

## 13. Тот же код в натуральную величину
{: id="13-our-code-at-the-size-of-a-real-model"}

Вернёмся к таблице из раздела 1. У opus-mt-en-ru форма базовой модели 2017 года, и наш класс построен по тому же чертежу. Соберём его с числами opus-mt-en-ru вместо наших и посчитаем параметры:

```python
opus = configs["opus-mt-en-ru (2020)"]
opus_sized = Transformer(
    vocab_size=opus["vocab_size"],
    d_model=opus["d_model"],
    n_heads=opus["encoder_attention_heads"],
    d_ff=opus["encoder_ffn_dim"],
    n_layers=opus["encoder_layers"],
    dropout=0.1,
    pad_id=opus["pad_token_id"],
)
opus_sized_params = sum(p.numel() for p in opus_sized.parameters())
print("our class at opus-mt-en-ru's size:", opus_sized_params, "parameters")
print(round(opus_sized_params / by_formula, 1), "times the size of our model")
```

<pre class="tfs-printed" markdown="0"><code>our class at opus-mt-en-ru&#x27;s size: 76147712 parameters
7.9 times the size of our model</code></pre>

Веса настоящей модели лежат в файле примерно на 300 МБ. Скачивать его не нужно, размер сообщает сам Hub, а при четырёх байтах на число мы можем отчитаться почти за каждый байт.

Два отличия от нашей модели известны заранее. Таблицы с синусоидами позиций (одну для энкодера и одну для декодера) Marian хранит в файле, а мы вычисляем на ходу. И ещё он прибавляет к выходным оценкам смещение.

```python
info = HfApi().model_info("Helsinki-NLP/opus-mt-en-ru", files_metadata=True)
file_size = [f.size for f in info.siblings if f.rfilename == "pytorch_model.bin"][0]

position_tables = 2 * opus["max_position_embeddings"] * opus["d_model"]
output_bias = opus["vocab_size"]
accounted = 4 * (opus_sized_params + position_tables + output_bias)

print("the real file:             ", file_size, "bytes")
print("our parameters and extras: ", accounted, "bytes")
left_over = file_size - accounted
print(f"left over: {left_over} bytes, {left_over / file_size:.3%} of the file")
```

<pre class="tfs-printed" markdown="0"><code>the real file:              306991893 bytes
our parameters and extras:  306938072 bytes
left over: 53821 bytes, 0.018% of the file</code></pre>

Неучтённые полсотни килобайт занимает сам формат файла: имена тензоров и заголовки.

<p class="takeaway" markdown="1">Переводчик, с которым нам предстоит потягаться, число в число повторяет модель, которую вы только что написали. Только размером он в 7,9 раза больше.</p>

Код модели лежит и в пакете курса, `tfs.model`, чтобы на следующих уроках его можно было импортировать и не переписывать заново. Убедимся, что это та же модель, вес в вес:

```python
from tfs.model import Transformer as PackagedTransformer

packaged = PackagedTransformer(VOCAB_SIZE, D_MODEL, N_HEADS, D_FF, N_LAYERS, DROPOUT, PAD)
packaged = packaged.to(device)
packaged.load_state_dict(model.state_dict())

src, tgt_in, _ = make_batch(lesson_pairs[:4])
model.eval()
packaged.eval()
with torch.no_grad():
    assert torch.allclose(packaged(src, tgt_in), model(src, tgt_in), atol=1e-5)
print("tfs.model.Transformer is the model of this lesson")
```

<pre class="tfs-printed" markdown="0"><code>tfs.model.Transformer is the model of this lesson</code></pre>

## Источники
{: id="references"}

1. {:#ref-1} Geva, M., Schuster, R., Berant, J., Levy, O. (2021). [Transformer Feed-Forward Layers Are Key-Value Memories](https://arxiv.org/abs/2012.14913). EMNLP. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} He, K., Zhang, X., Ren, S., Sun, J. (2016). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). CVPR. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Elhage, N. et al. (2021). [A Mathematical Framework for Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html). *Отсюда пошёл «остаточный поток».* <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Ba, J. L., Kiros, J. R., Hinton, G. E. (2016). [Layer Normalization](https://arxiv.org/abs/1607.06450). <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Press, O., Wolf, L. (2017). [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859). EACL. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., Polosukhin, I. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS.
7. {:#ref-7} Bahdanau, D., Cho, K., Bengio, Y. (2015). [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473). ICLR. *Само внимание придумали для перевода, за три года до трансформера.*
8. {:#ref-8} Rush, A. (2018). [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/). *Статья, разобранная на PyTorch строка за строкой.*
9. {:#ref-9} Junczys-Dowmunt, M. et al. (2018). [Marian: Fast Neural Machine Translation in C++](https://arxiv.org/abs/1804.00344). ACL.
10. {:#ref-10} Tiedemann, J., Thottingal, S. (2020). [OPUS-MT: Building open translation services for the World](https://aclanthology.org/2020.eamt-1.61/). EAMT.
11. {:#ref-11} Karpathy, A. (2019). [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/).
12. {:#ref-12} Конфигурации моделей: [GPT-2](https://huggingface.co/openai-community/gpt2), [opus-mt-en-ru](https://huggingface.co/Helsinki-NLP/opus-mt-en-ru), [Llama 3.1 8B](https://huggingface.co/meta-llama/Llama-3.1-8B), [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3).
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformers-from-scratch-01-tokenization/">← Урок 1. Токенизация и BPE с нуля</a> <a href="/blog/2026/transformers-from-scratch-03-training/">Урок 3. Учим трансформер переводить →</a></p>

{% endraw %}
