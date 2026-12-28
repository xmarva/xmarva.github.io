---
layout: post
lang: ru
permalink: /ru/blog/2026/transformers-from-scratch-03-training/
title: "Учим трансформер переводить"
date: 2025-07-22 12:00:00
last_updated: 2026-11-02
description: "Полмиллиона пар предложений, бесплатная видеокарта и трансформер, который учится переводить. Слова он выбирает жадно, лучевым поиском и сэмплированием"
tags: [transformers-from-scratch, training, decoding, beam-search, pytorch]
categories: machine-learning
thumbnail: /assets/posts/tfs/03/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/tfs/03/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Трансформеры с нуля до продакшена</strong> · урок 3 из 10 · <a href="/teaching/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformers-from-scratch-03-training-decoding">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformers-from-scratch/blob/main/notebooks/colab/03_training.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformers-from-scratch">код на GitHub</a></p>

Нейросеть, которая умеет переводить, на редкость постоянна: дайте ей одно предложение дважды, и оба раза перевод выйдет слово в слово тот же. Чат-бот на один и тот же вопрос может сейчас ответить так, а через минуту иначе. А между тем сети у них внутри — близкая родня, так что дело не в самой сети.

Дело в том, что происходит после неё. Любая такая модель выдаёт лишь вероятности следующего токена, а в текст их превращает отдельная процедура, **декодирование**. Вот с какими настройками декодирования выпущены четыре настоящие модели (всё взято из их собственных файлов конфигурации):

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/03/ru/hero-light.png" width="760" alt="Переводчики ищут, а чат-модели сэмплируют. У opus-mt-en-ru и m2m100 лучевой поиск с 4 и 5 лучами, Llama 3.1 Instruct и Qwen 2.5 Instruct сэмплируют с температурой 0,6 и 0,7" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/03/ru/hero-dark.png" width="760" alt="Переводчики ищут, а чат-модели сэмплируют. У opus-mt-en-ru и m2m100 лучевой поиск с 4 и 5 лучами, Llama 3.1 Instruct и Qwen 2.5 Instruct сэмплируют с температурой 0,6 и 0,7" loading="lazy">

Переводчики *ищут* самое вероятное предложение. Чат-модели *сэмплируют*: каждый следующий токен они вытягивают наугад, как жребий, и чем токен вероятнее, тем чаще он выпадает. К концу урока вы напишете оба способа и увидите, почему каждая сторона выбрала свой.

Но сначала нужны вероятности, которые стоило бы превращать в текст. На втором уроке наш трансформер вышел наполовину попугаем, наполовину зубрилой: он умел повторить только что прочитанный токен да отбарабанить шестнадцать заученных предложений.

Теперь он сядет за настоящую учёбу: полмиллиона пар предложений, минут двадцать на бесплатной видеокарте и рецепт из статьи 2017 года. В рецепт входят батчи, отмеренные в токенах, сглаженная функция потерь, Adam с разогревом и арифметика половинной точности. Каждую деталь мы сперва разберём и проверим, а потом поставим в цикл.

**Что мы сделаем**

1. Разложим полмиллиона пар по батчам, в которых почти ничего не пропадает впустую.
2. Соберём шаг обучения: сглаживание меток, Adam с расписанием скорости обучения из статьи, обрезку градиента и смешанную точность. А чтобы понять, зачем нужен разогрев, попробуем обойтись без него.
3. Обучим трансформер со второго урока и почитаем, что он пишет после каждой эпохи.
4. Напишем три способа декодирования: жадный, лучевой поиск и сэмплирование.
5. Заглянем внутрь: смотрит ли теперь *сказала* на *she*? И поставим нашу модель рядом с opus-mt-en-ru.

**Что понадобится**: видеокарта. В Kaggle её включают в меню *Settings → Accelerator → GPU*, а в Colab в меню *Runtime → Change runtime type → T4 GPU*.

Данные и токенизатор первого урока ноутбук скачает сам, модель возьмёт со второго и на всё потратит меньше часа.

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
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from tfs.model import Transformer
from tfs.viz import heatmap
from tokenizers import Tokenizer

SMOKE = env.smoke()  # CI runs the lesson on a tiny slice; you train in full
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda" or SMOKE, "This lesson trains a model: switch to a GPU (see above)."
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

Данные и токенизатор первого урока лежат на Hugging Face Hub, оттуда их и берём:

```python
tokenizer_path = hf_hub_download("xmarva/tfs-bpe-en-ru-16k", "tokenizer.json")
tokenizer = Tokenizer.from_file(tokenizer_path)

splits = {}
for name in ["train", "validation", "test"]:
    path = hf_hub_download(
        "xmarva/tfs-tatoeba-en-ru", f"data/{name}.parquet", repo_type="dataset"
    )
    splits[name] = pd.read_parquet(path)
train, valid, test = splits["train"], splits["validation"], splits["test"]

VOCAB_SIZE = tokenizer.get_vocab_size()
PAD = tokenizer.token_to_id("<pad>")
BOS = tokenizer.token_to_id("<bos>")
EOS = tokenizer.token_to_id("<eos>")
print("train:", len(train), "validation:", len(valid), "test:", len(test))
```

<pre class="tfs-printed" markdown="0"><code>train: 508093 validation: 10370 test: 36385</code></pre>

## 1. Как вероятности превращаются в текст
{: id="1-how-real-models-turn-probabilities-into-text"}

Готового предложения модель вроде нашей не выдаёт никогда. На каждом шаге она назначает вероятность каждому токену словаря, зная исходное предложение и всё, что уже написано. Вот как opus-mt-en-ru, переводчик, с которым мы потягаемся на четвёртом уроке, справляется с предложением, сопровождающим нас весь курс:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/03/ru/decode-steps-light.png" width="760" alt="Перевод пишется по одному токену. opus-mt-en-ru переводит «The researcher said she was exhausted», показаны четыре шага и по четыре самых вероятных продолжения на каждом. Когда дело доходит до глагола, «сказал» получает 0,52, «сказала» 0,20, а суффикс «ница» 0,03. Если всякий раз брать самый вероятный токен, выйдет «Исследователь сказал, что она устала»" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/03/ru/decode-steps-dark.png" width="760" alt="Перевод пишется по одному токену. opus-mt-en-ru переводит «The researcher said she was exhausted», показаны четыре шага и по четыре самых вероятных продолжения на каждом. Когда дело доходит до глагола, «сказал» получает 0,52, «сказала» 0,20, а суффикс «ница» 0,03. Если всякий раз брать самый вероятный токен, выйдет «Исследователь сказал, что она устала»" loading="lazy">

Одни шаги даются легко: после *Ис* почти вся вероятность уходит продолжению *следователь*. На других есть над чем подумать. Дойдя до глагола, модель отдаёт мужскому *сказал* примерно половину, женскому *сказала* пятую часть и даже приберегает крошечную долю для суффикса *ница*, с которым исследователь стал бы женщиной.

Сама модель ничего не выбирает, её дело — назвать числа. Какой токен будет написан, решает **декодирование**, и на картинке оно самое простое: на каждом шаге берётся токен с наибольшей вероятностью. Отсюда и мужской род в переводе, к которому мы вернёмся в разделе 8.

Рядом с моделью на Hugging Face Hub может лежать файл `generation_config.json`, где авторы записывают, как они советуют её декодировать. Прочтём четыре таких файла, два от переводчиков и два от чат-моделей:

```python
GENERATION_CONFIGS = {
    "opus-mt-en-ru (translator)": "Helsinki-NLP/opus-mt-en-ru",
    "m2m100 418M (translator)": "facebook/m2m100_418M",
    "Llama 3.1 8B Instruct (chat)": "unsloth/Meta-Llama-3.1-8B-Instruct",
    "Qwen 2.5 7B Instruct (chat)": "Qwen/Qwen2.5-7B-Instruct",
}

rows = []
for name, repo in GENERATION_CONFIGS.items():
    with open(hf_hub_download(repo, "generation_config.json")) as f:
        config = json.load(f)
    rows.append(
        {
            "model": name,
            "beams": config.get("num_beams", 1),
            "samples": config.get("do_sample", False),
            "temperature": config.get("temperature", "–"),
            "top-p": config.get("top_p", "–"),
        }
    )
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">beams</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">samples</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">temperature</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">top-p</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">opus-mt-en-ru (translator)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">False</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">–</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">–</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">m2m100 418M (translator)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">False</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">–</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">–</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Llama 3.1 8B Instruct (chat)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.90</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen 2.5 7B Instruct (chat)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.80</td></tr></tbody></table></div>

Один переводчик ведёт 4 **луча** (beams), другой 5. Лучами называют варианты перевода, которые продолжаются параллельно. С ними модель может искать самое вероятное предложение целиком, а к нему не всегда приводит самое вероятное следующее слово.

Чат-модели **сэмплируют**, причём с **температурой** ниже 1 и порогом **top-p**. Этими настройками регулируют, насколько смелым бывает случайный выбор. Всё это, от лучей до порога, мы построим в разделах 8 и 9.

За разницей в настройках стоит разное представление о хорошем ответе. От перевода ждут верности, от собеседника — живости и разнообразия.

## 2. План обучения
{: id="2-the-plan"}

Обучение — это один и тот же шаг, повторённый тысячи раз. Каждой детали этого шага в уроке отведён свой раздел:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/03/ru/step-light.png" width="760" alt="Из чего состоит один шаг обучения. Батч пар проходит через трансформер, функция потерь сравнивает его логиты с правильными ответами, обратный проход вычисляет градиенты, их обрезают, и Adam обновляет веса со скоростью обучения из расписания" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/03/ru/step-dark.png" width="760" alt="Из чего состоит один шаг обучения. Батч пар проходит через трансформер, функция потерь сравнивает его логиты с правильными ответами, обратный проход вычисляет градиенты, их обрезают, и Adam обновляет веса со скоростью обучения из расписания" loading="lazy">

Словами схема читается так. Берём батч пар предложений и просим модель оценить на каждой позиции все возможные следующие токены. Измеряем, насколько эти оценки далеки от правильных ответов (это **функция потерь**). Обратным распространением ошибки вычисляем, как изменить каждый вес, чтобы потеря уменьшилась (это **градиенты**), и чуть-чуть сдвигаем все веса в нужную сторону.

Насколько далеко их сдвигать, решает **скорость обучения**, а то, как сама скорость меняется по ходу дела, называется **расписанием**.

## 3. Батчи, которые не возят воздух
{: id="3-batches"}

Видеокарта глотает данные батчами, и надо решить, что считать батчем. Но сперва раз и навсегда превратим все предложения в номера токенов, чтобы цикл обучения к тексту больше не прикасался. `encode_batch` прогоняет через токенизатор, написанный на Rust, много предложений параллельно:

```python
if SMOKE:
    train = train.sample(3_000, random_state=SEED)
    valid = valid.head(300)


def encode_all(sentences):
    return [encoding.ids for encoding in tokenizer.encode_batch(list(sentences))]


start = time.perf_counter()
train_src, train_tgt = encode_all(train.en), encode_all(train.ru)
valid_src, valid_tgt = encode_all(valid.en), encode_all(valid.ru)
seconds = round(time.perf_counter() - start, 1)
print("tokenized", len(train_src) + len(valid_src), "pairs in", seconds, "s")
```

<pre class="tfs-printed" markdown="0"><code>tokenized 518463 pairs in 35.7 s</code></pre>

Какой длины получаются предложения, если мерить в токенах?

```python
en_lengths = [len(ids) for ids in train_src]
ru_lengths = [len(ids) for ids in train_tgt]

fig, ax = plt.subplots(figsize=(6.4, 3))
bins = np.arange(0, max(en_lengths + ru_lengths) + 2)
ax.hist(en_lengths, bins=bins, color=COLORS["enc"], alpha=0.6, label="English")
ax.hist(ru_lengths, bins=bins, histtype="step", color=COLORS["dec"], label="Russian")
ax.set_yscale("log")  # to see the rare long sentences next to the common short ones
ax.set_xlabel("tokens per sentence")
ax.set_ylabel("sentences")
ax.set_title("Tatoeba sentences are short")
ax.legend()
plt.show()

print("longest English:", max(en_lengths), "tokens; longest Russian:", max(ru_lengths))
```

<img class="tfs-output" src="/assets/posts/tfs/03/ru/output-01.png" alt="Предложения в Tatoeba короткие. Гистограмма числа токенов в английских и русских предложениях обучающей части, шкала по вертикали логарифмическая" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>longest English: 90 tokens; longest Russian: 90</code></pre>

Большинству предложений хватает горстки токенов, но далеко вправо тянется хвост длинных, и он ещё тоньше, чем кажется: шкала логарифмическая. Для видеокарты от этого хвоста одни убытки.

В батче все предложения дополняют заполнителем до длины самого длинного, и пустая позиция стоит видеокарте столько же, сколько настоящая. Из-за одного длинного предложения почти весь батч оказался бы набит заполнителем, попросту говоря, воздухом. Поэтому те немногие пары, где хотя бы одна сторона длиннее 64 токенов, мы пропустим:

```python
MAX_LEN = 64

keep = []
for i in range(len(train_src)):
    if len(train_src[i]) <= MAX_LEN and len(train_tgt[i]) + 1 <= MAX_LEN:  # +1: <bos>/<eos>
        keep.append(i)
print("training pairs kept:", len(keep), "of", len(train_src))
```

<pre class="tfs-printed" markdown="0"><code>training pairs kept: 508021 of 508093</code></pre>

Набирать в каждый батч одинаковое число предложений тоже невыгодно: батч из длинных обойдётся намного дороже батча из коротких. Поэтому размер батча меряют в **токенах**. Предложения добавляют до тех пор, пока батч вместе с заполнителем укладывается в `MAX_TOKENS` позиций.

А раз заполнитель — работа впустую, важно и то, *какие* предложения окажутся соседями. Сравним случайный батч с батчем из предложений примерно одинаковой длины. Фиолетовым закрашены настоящие токены, серым заполнитель:

```python
def pad_batch(sequences):
    longest = max(len(ids) for ids in sequences)
    batch = torch.full((len(sequences), longest), PAD)
    for row, ids in enumerate(sequences):
        batch[row, : len(ids)] = torch.tensor(ids)
    return batch


by_length = sorted(keep, key=lambda i: len(train_tgt[i]))  # shortest Russian first
examples = {
    "random": random.sample(keep, 12),
    "similar lengths": by_length[len(by_length) // 2 :][:12],  # 12 pairs from the middle
}

for name, rows_of_batch in examples.items():
    batch = pad_batch([train_tgt[i] for i in rows_of_batch])
    padding = (batch == PAD).float().mean().item()
    title = f"A {name} batch: {padding:.0%} padding"
    heatmap(batch != PAD, low="grid", cell=0.18, title=title)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/03/ru/output-02.png" alt="Случайный батч больше чем наполовину состоит из заполнителя. Двенадцать русских предложений, по строке на каждое; фиолетовым показаны токены, серым заполнитель, его 57 %" loading="lazy">

<img class="tfs-output" src="/assets/posts/tfs/03/ru/output-03.png" alt="Предложениям одной длины заполнитель не нужен вовсе. Двенадцать строк по семь токенов, и все клетки фиолетовые" loading="lazy">

Обычно соседей подбирают **группировкой по длине** (bucketing). Пары сортируют по длине, отсортированный список режут на батчи, а порядок батчей перемешивают. За эпоху модель по-прежнему видит длины вперемешку, зато в каждом отдельном батче заполнителя почти нет.

Так и поступает `make_batches`, а заодно строит три тензора, без которых, как мы знаем со второго урока, шага обучения не сделать. Это номера английских токенов, номера русских с `<bos>` впереди, которые читает декодер, и номера русских с `<eos>` в конце, которые он должен предсказать.

```python
def make_batches(src, tgt, rows, max_tokens, sort=True):
    if sort:
        # similar lengths side by side
        rows = sorted(rows, key=lambda i: (len(tgt[i]), len(src[i])))
    batches, current, longest = [], [], 0
    for i in rows:
        new_longest = max(longest, len(src[i]), len(tgt[i]) + 1)
        if current and new_longest * (len(current) + 1) > max_tokens:  # the batch is full
            batches.append(current)
            current, new_longest = [], max(len(src[i]), len(tgt[i]) + 1)
        current.append(i)
        longest = new_longest
    batches.append(current)

    tensors = []
    for batch in batches:
        src_ids = pad_batch([src[i] for i in batch])
        tgt_in = pad_batch([[BOS] + tgt[i] for i in batch])
        tgt_out = pad_batch([tgt[i] + [EOS] for i in batch])
        tensors.append((src_ids, tgt_in, tgt_out))
    return tensors


def padding_share(batches):
    real, total = 0, 0
    for src_ids, _, tgt_out in batches:
        real += int((src_ids != PAD).sum() + (tgt_out != PAD).sum())
        total += src_ids.numel() + tgt_out.numel()
    return 1 - real / total


MAX_TOKENS = 6_000  # positions per batch and side, padding included

train_batches = make_batches(train_src, train_tgt, keep, MAX_TOKENS)
valid_batches = make_batches(valid_src, valid_tgt, range(len(valid_src)), MAX_TOKENS)
print("training batches:", len(train_batches), "validation batches:", len(valid_batches))
print(f"padding in the bucketed batches: {padding_share(train_batches):.1%}")
```

<pre class="tfs-printed" markdown="0"><code>training batches: 814 validation batches: 22
padding in the bucketed batches: 1.8%</code></pre>

Заполнителя почти не осталось. Чтобы оценить выигрыш, оставим прежний предел токенов, а пары возьмём в случайном порядке:

```python
random_rows = random.sample(keep, len(keep))
unsorted = make_batches(train_src, train_tgt, random_rows, MAX_TOKENS, sort=False)
print(f"padding in random batches: {padding_share(unsorted):.1%}")
print("random batches:", len(unsorted), "bucketed:", len(train_batches))
del unsorted  # only needed for the comparison
```

<pre class="tfs-printed" markdown="0"><code>padding in random batches: 70.6%
random batches: 2733 bucketed: 814</code></pre>

<p class="takeaway" markdown="1">В случайных батчах заполнитель съедает 70,6 % позиций, в сгруппированных по длине 1,8 %. Чтобы пройти одни и те же данные, со случайными батчами нужно 2733 шага, а со сгруппированными 814.</p>

Даром группировка не даётся. Когда в батче лежат предложения одной длины, его градиент чуть хуже представляет все данные, чем градиент случайного батча. На практике это безвредно, если порядок батчей каждую эпоху перемешивать, да и авторы статьи группировали пары точно так же.

## 4. Функция потерь, которая разрешает сомневаться
{: id="4-the-loss-smoothed"}

Функция потерь у нас та же, что на втором уроке, перекрёстная энтропия. На каждой позиции модель превращает логиты $$\mathbf{z}$$, то есть свои сырые оценки токенов, в вероятности с помощью softmax, $$p_j = e^{z_j} / \sum_k e^{z_k}$$, и платит $$-\log p_y$$, где $$y$$ — правильный токен:

$$\mathcal{L} = -\log p_y.$$

Величину $$-\log p$$ удобно понимать как удивление. Модель, которая дала правильному токену вероятность 1, нисколько не удивлена и платит 0. За вероятность 0,5 она заплатит 0,69. А если она была уверена в чём-то другом и оставила правильному токену 0,01, самоуверенность обойдётся ей в 4,6, и при $$p_y \to 0$$ цена растёт без предела.

Среднее этой величины по всем целевым токенам батча — то самое число, которое обучение старается уменьшить.

Ту же функцию потерь можно записать как сумму по всему словарю. Тогда видно, что она сравнивает распределение модели $$p$$ с целевым распределением $$q$$, в котором вся вероятность отдана правильному токену:

$$\mathcal{L} = -\sum_{j=1}^{\lvert\mathcal{V}\rvert} q_j \log p_j, \qquad q_j = \begin{cases} 1 & j = y \\ 0 &
\text{иначе.} \end{cases}$$

Такая цель требует полной уверенности. А в наших данных, как вы помните по первому уроку, у предложения *He's stupid.* больше двух десятков правильных переводов, и полная уверенность в одном из них заведомо неуместна. **Сглаживание меток** (label smoothing)<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., Wojna, Z. (2016). Rethinking the Inception Architecture for Computer Vision. CVPR. Label smoothing.">1</a>]</sup>, которое в статье 2017 года применили с $$\varepsilon = 0{,}1$$, эту цель смягчает. Правильному токену остаётся доля $$1 - \varepsilon$$, а доля $$\varepsilon$$ размазывается поровну по всему словарю:

$$q_j = (1 - \varepsilon)\,[j = y] + \frac{\varepsilon}{\lvert\mathcal{V}\rvert}.$$

Обе мысли умещаются на одной картинке: слева цена вероятности, справа две цели. Цели нарисованы для словаря из восьми токенов, иначе размазанную часть было бы не разглядеть (у нас каждому из шестнадцати тысяч токенов достаётся $$\varepsilon / 16\,000$$):

```python
EPSILON = 0.1

fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.3, 1]})

ax = axes[0]
p_right = np.linspace(0.005, 1, 400)
ax.plot(p_right, -np.log(p_right), color=COLORS["data"])
for p_value in [0.9, 0.5, 0.1, 0.01]:
    surprise = -math.log(p_value)
    ax.plot(p_value, surprise, "o", color=COLORS["data"])
    ax.annotate(f"p = {p_value}: {surprise:.2f}", (p_value, surprise), xytext=(8, 4),
                textcoords="offset points", fontsize=9)
ax.set_xlabel("probability the model gives the right token")
ax.set_ylabel("loss, −log p")
ax.set_title("The price of a probability")

ax = axes[1]
tokens = np.arange(8)
one_hot = np.zeros(8)
one_hot[2] = 1  # token 2 is the right one
smoothed = (1 - EPSILON) * one_hot + EPSILON / 8
ax.bar(tokens - 0.2, one_hot, width=0.38, color=COLORS["muted"], label="plain target")
label = f"smoothed, ε = {EPSILON}"
ax.bar(tokens + 0.2, smoothed, width=0.38, color=COLORS["data"], label=label)
ax.set_xticks(tokens, [f"t{k}" for k in tokens])
ax.set_xlabel("token (a vocabulary of 8)")
ax.set_title("Two targets")
ax.legend(fontsize=9)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/03/ru/output-04.png" alt="Цена вероятности и две цели обучения. Слева потеря −log p падает от 4,61 при p = 0,01 до 0,11 при p = 0,9. Справа обычная цель отдаёт токену t2 всю единицу, а сглаженная оставляет ему чуть больше 0,9 и раздаёт понемногу каждому из восьми токенов" loading="lazy">

Почему от цели так много зависит? Всё дело в градиенте. Продифференцируйте функцию потерь по логитам, и почти всё сократится:

$$\frac{\partial \mathcal{L}}{\partial z_j} = p_j - q_j.$$

Обучение сдвигает каждый логит пропорционально тому, насколько вероятность модели отстоит от цели. Логит правильного токена поднимается самое большее на $$1 - p_y$$, каждый из остальных опускается на свою собственную вероятность.

При обычной цели правильный токен перестанут подталкивать вверх, только когда $$p_y = 1$$, а для этого его логиту пришлось бы уйти от остальных бесконечно далеко.

При сглаженной цели толчки прекращаются на $$p = q$$, и модели выгодно быть уверенной *почти* полностью. По словам авторов статьи, перплексия (мера неуверенности модели, о ней речь впереди) от этого портится, потому что модель учится сомневаться. Зато переводы становятся лучше.

Сверим обе формулы, функцию потерь и её градиент, с PyTorch. Пяти токенов хватит, чтобы всё можно было проследить глазами:

```python
scores = torch.tensor([[2.0, 0.5, -1.0, 0.0, 1.0]], requires_grad=True)  # one position
right = torch.tensor([0])  # the right token is token 0

q = torch.full((1, 5), EPSILON / 5)  # spread epsilon evenly...
q[0, 0] += 1 - EPSILON  # ...and keep the rest on the right token

p = scores.softmax(dim=-1)
ours = -(q * p.log()).sum()
theirs = F.cross_entropy(scores, right, label_smoothing=EPSILON)
assert torch.allclose(ours, theirs)

theirs.backward()  # the gradient of PyTorch's loss with respect to the scores
assert torch.allclose(scores.grad, p - q)

print("target q:      ", q)
print("probabilities: ", p.detach().round(decimals=4))
print("gradient p - q:", scores.grad.round(decimals=4))
print("loss:", round(ours.item(), 4), "= PyTorch's", round(theirs.item(), 4))
```

<pre class="tfs-printed" markdown="0"><code>target q:       tensor([[0.9200, 0.0200, 0.0200, 0.0200, 0.0200]])
probabilities:  tensor([[0.5630, 0.1256, 0.0280, 0.0762, 0.2071]])
gradient p - q: tensor([[-0.3570,  0.1056,  0.0080,  0.0562,  0.1871]])
loss: 0.7244 = PyTorch&#x27;s 0.7244</code></pre>

У правильного токена градиент отрицательный, значит, его логит вырастет. У четырёх остальных он положительный, и их логиты опустятся.

Когда дойдёт до кривых обучения, вспомните об одном следствии: со сглаженной целью потеря не может упасть до нуля. Наименьшее значение она принимает при $$p = q$$, и равно оно энтропии самого $$q$$:

```python
q_right = 1 - EPSILON + EPSILON / VOCAB_SIZE
q_other = EPSILON / VOCAB_SIZE
floor = -(q_right * math.log(q_right) + (VOCAB_SIZE - 1) * q_other * math.log(q_other))
print("lowest possible smoothed loss:", round(floor, 3))
```

<pre class="tfs-printed" markdown="0"><code>lowest possible smoothed loss: 1.293</code></pre>

Поэтому следить мы будем за двумя разными числами. Сглаженная потеря, на которой модель учится, выровняется где-то над этим пределом. А обычную перекрёстную энтропию на валидационной части мы на самом деле и хотим сделать как можно меньше.

## 5. Каким шагом спускаться к минимуму
{: id="5-the-optimizer-and-the-learning-rate"}

### Градиентный спуск и скорость обучения
{: id="gradient-descent-and-what-the-learning-rate-does"}

Градиент $$\nabla \mathcal{L}(\theta)$$ показывает, в какую сторону функция потерь растёт быстрее всего. **Градиентный спуск** шагает в противоположную, а размер шага задаёт **скорость обучения** $$\eta$$:

$$\theta \leftarrow \theta - \eta\, \nabla \mathcal{L}(\theta).$$

Насколько большой может быть $$\eta$$? Ответ виден уже на простейшей функции потерь. Возьмём один вес и параболу $$\mathcal{L}(\theta) = \tfrac{\lambda}{2}\theta^2$$, где кривизна $$\lambda$$ говорит, насколько круты её склоны. Градиент у неё $$\lambda\theta$$, так что один шаг даёт

$$\theta_{t+1} = \theta_t - \eta\lambda\theta_t = (1 - \eta\lambda)\,\theta_t.$$

С каждым шагом расстояние до минимума умножается на $$1 - \eta\lambda$$. При $$0 < \eta\lambda < 1$$ вес подползает к минимуму с одной стороны. Между 1 и 2 он скачет через минимум туда и обратно, но с каждым разом приземляется ближе. А при $$\eta\lambda > 2$$ всякий прыжок промахивается сильнее предыдущего, и обучение расходится. Испытаем четыре скорости обучения на параболе с $$\lambda = 1$$:

```python
def descend(eta, curvature=1.0, start=3.0, n_steps=8):
    theta = start
    path = [theta]
    for _ in range(n_steps):
        gradient = curvature * theta
        theta = theta - eta * gradient
        path.append(theta)
    return np.array(path)


grid = np.linspace(-5, 5, 200)
fig, axes = plt.subplots(1, 4, figsize=(11, 2.8), sharey=True)
for ax, eta in zip(axes, [0.1, 0.6, 1.6, 2.1]):
    path = descend(eta)
    shown = path[np.abs(path) <= 5]  # a diverging path leaves the picture: draw what fits
    ax.plot(grid, grid**2 / 2, color=COLORS["grid"], linewidth=3)
    ax.plot(shown, shown**2 / 2, "-o", color=COLORS["enc"], markersize=4, linewidth=1.2)
    factor = 1 - eta  # 1 - eta * curvature, with curvature 1
    shown_factor = f"{factor:.1f}".replace("-", "−")  # a typographic minus
    if factor < 0:
        shown_factor = f"({shown_factor})"
    verdict = "diverges" if abs(factor) > 1 else "converges"
    ax.set_title(f"η = {eta}: ×{shown_factor} per step, {verdict}", fontsize=10)
    ax.set_xticks([])
axes[0].set_ylabel("loss")
plt.tight_layout()
plt.show()

for eta in [0.1, 0.6, 1.6, 2.1]:
    distance = abs(descend(eta)[-1])
    print(f"η = {eta}: {distance:.2f} from the minimum after 8 steps, starting from 3")
```

<img class="tfs-output" src="/assets/posts/tfs/03/ru/output-05.png" alt="Скорость обучения решает, сойдётся ли спуск. При η = 0,1 и η = 0,6 точка подходит к минимуму параболы с одной стороны, при η = 1,6 скачет через него и всё-таки сходится, при η = 2,1 каждый прыжок уносит её дальше" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>η = 0.1: 1.29 from the minimum after 8 steps, starting from 3
η = 0.6: 0.00 from the minimum after 8 steps, starting from 3
η = 1.6: 0.05 from the minimum after 8 steps, starting from 3
η = 2.1: 6.43 from the minimum after 8 steps, starting from 3</code></pre>

У настоящей функции потерь миллионы направлений, у каждого своя кривизна, а скорость обучения одна на всех. Потолок ей ставит самое крутое направление: выше $$\eta = 2 / \lambda_{\max}$$ спуск вдоль него расходится.

Расплачиваться за это приходится самому пологому. Вдоль него расстояние до минимума умножается за шаг на $$1 - \eta\lambda_{\min}$$, а если кривизны сильно различаются, это едва меньше единицы. Вот овраг, который поперёк в 100 раз круче, чем вдоль, $$\mathcal{L}(\theta) = \tfrac12(100\,\theta_1^2 + \theta_2^2)$$. Спуск по нему расходится при любой $$\eta$$ больше $$2/100 = 0{,}02$$.

### Adam
{: id="adam"}

В статье 2017 года и почти во всех трансформерах после неё веса обновляет оптимизатор **Adam**<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Kingma, D. P., Ba, J. (2015). Adam: A Method for Stochastic Optimization. ICLR.">2</a>]</sup>. Размер шага у него для каждого веса свой. Чтобы его найти, Adam ведёт по каждому весу два скользящих средних, самого градиента и его квадрата:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/03/ru/adam-light.png" width="760" alt="Как Adam обновляет один вес. По градиенту ведутся два скользящих средних, m самого градиента и v его квадрата; после поправки на нулевое начало вес сдвигается на η, умноженную на m̂ и делённую на корень из v̂" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/03/ru/adam-dark.png" width="760" alt="Как Adam обновляет один вес. По градиенту ведутся два скользящих средних, m самого градиента и v его квадрата; после поправки на нулевое начало вес сдвигается на η, умноженную на m̂ и делённую на корень из v̂" loading="lazy">

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1)\, g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2)\, g_t^2,$$

$$\hat m_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat v_t = \frac{v_t}{1 - \beta_2^t}, \qquad
\theta_t = \theta_{t-1} - \eta\, \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}.$$

- $$g_t$$ — градиент этого веса на шаге $$t$$.
- $$m_t$$ — его среднее примерно за последние $$1 / (1 - \beta_1)$$ шагов. Шум, который меняется от батча к батчу, взаимно гасится, а направление, которое держится, накапливается. Это накопление называют импульсом (momentum).
- $$v_t$$ — среднее его квадрата, так что $$\sqrt{v_t}$$ показывает, какой величины градиент бывает обычно.
- $$\hat m_t, \hat v_t$$ — те же средние с поправкой. Оба начинаются с 0 и на первых шагах были бы занижены. Деление на $$1 - \beta^t$$ это исправляет, а по мере того как $$\beta^t \to 0$$, поправка сходит на нет.
- $$\hat m_t / \sqrt{\hat v_t}$$ — градиент, измеренный в единицах своей обычной величины. Он близок к $$\pm 1$$, когда градиент постоянен, и меньше, когда тот шумит. Поэтому каждый вес сдвигается самое большее примерно на $$\eta$$, велики его градиенты или ничтожны, и по крутому и пологому направлениям оврага Adam движется с похожей скоростью.
- $$\epsilon$$ не даёт поделить на ноль.

В статье взяли $$\beta_1 = 0{,}9$$, $$\beta_2 = 0{,}98$$, $$\epsilon = 10^{-9}$$. Код ниже повторяет формулу строчка в строчку, только обновляет сразу целый тензор весов:

```python
def adam_step(theta, gradient, state, step, eta, beta1=0.9, beta2=0.98, eps=1e-9):
    state["m"] = beta1 * state["m"] + (1 - beta1) * gradient
    state["v"] = beta2 * state["v"] + (1 - beta2) * gradient**2
    m_hat = state["m"] / (1 - beta1**step)
    v_hat = state["v"] / (1 - beta2**step)
    return theta - eta * m_hat / (v_hat.sqrt() + eps)
```

Пустим Adam в тот же овраг наперегонки с простым градиентным спуском. А для проверки проделаем то же самое с `torch.optim.Adam` из PyTorch, который при тех же настройках обязан прийти ровно в ту же точку:

```python
curvatures = torch.tensor([100.0, 1.0])  # steep across, flat along


def valley_loss(theta):
    return 0.5 * (curvatures * theta**2).sum()


start = torch.tensor([-1.0, 4.0])
n_steps = 60

gradient_descent = [start]
theta = start
for _ in range(n_steps):
    gradient = curvatures * theta  # the gradient of the valley
    theta = theta - 0.019 * gradient  # just below the limit of 0.02
    gradient_descent.append(theta)

adam_path = [start]
theta = start
state = {"m": torch.zeros(2), "v": torch.zeros(2)}
for step in range(1, n_steps + 1):
    theta = adam_step(theta, curvatures * theta, state, step, eta=0.1)
    adam_path.append(theta)

weights = start.clone().requires_grad_()
reference = torch.optim.Adam([weights], lr=0.1, betas=(0.9, 0.98), eps=1e-9)
for _ in range(n_steps):
    reference.zero_grad()
    valley_loss(weights).backward()
    reference.step()
assert torch.allclose(adam_path[-1], weights.detach(), atol=1e-6)
print("adam_step lands where torch.optim.Adam does:", adam_path[-1].tolist())
```

<pre class="tfs-printed" markdown="0"><code>adam_step lands where torch.optim.Adam does: [0.021380223333835602, -0.09399668872356415]</code></pre>

```python
x_grid, y_grid = np.meshgrid(np.linspace(-1.4, 1.4, 200), np.linspace(-1, 4.5, 200))
landscape = 0.5 * (100 * x_grid**2 + y_grid**2)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
paths = [("gradient descent, η = 0.019", gradient_descent), ("Adam, η = 0.1", adam_path)]
for ax, (title, path) in zip(axes, paths):
    path = torch.stack(path).numpy()
    levels = np.geomspace(0.05, 100, 12)  # contour lines of the loss
    ax.contour(x_grid, y_grid, landscape, levels=levels, colors=COLORS["grid"])
    ax.plot(path[:, 0], path[:, 1], "-o", color=COLORS["enc"], markersize=3, linewidth=1.2)
    ax.plot(0, 0, "*", color=COLORS["dec"], markersize=12)  # the minimum
    final_loss = valley_loss(torch.tensor(path[-1]))
    ax.set_title(f"{title}: loss {final_loss:.3f} after {n_steps} steps", fontsize=10)
    ax.set_xlabel("θ₁, steep")
    ax.grid(False)
axes[0].set_ylabel("θ₂, flat")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/03/ru/output-06.png" alt="Градиентный спуск мечется по склонам, Adam сбегает вниз. Слева спуск скачет поперёк оврага и через 60 шагов ещё далеко от минимума, потеря 0,801. Справа Adam спускается волной, которая быстро затухает, и оказывается почти в минимуме, потеря 0,027" loading="lazy">

Градиентный спуск идёт с самой большой скоростью обучения, какую терпит крутое направление. Поперёк оврага его бросает от склона к склону, а вдоль он еле ползёт, и после шестидесяти шагов до минимума всё ещё далеко. У Adam шаги в обоих направлениях примерно одинаковой длины, поэтому он бодро спускается вдоль оврага, по инерции проскакивает минимум и возвращается к нему всё меньшими петлями.

Велика ли разница, зависит от формы оврага. Сделаем его поперёк в 25, 100 и 400 раз круче, чем вдоль. Градиентному спуску каждый раз дадим лучшую для него скорость обучения, чуть ниже $$2/\lambda_{\max}$$, а $$\eta$$ у Adam трогать не будем:

```python
def final_point_gradient_descent(curvatures, eta, n_steps=60):
    theta = start
    for _ in range(n_steps):
        theta = theta - eta * curvatures * theta
    return theta


def final_point_adam(curvatures, eta, n_steps=60):
    theta = start
    state = {"m": torch.zeros(2), "v": torch.zeros(2)}
    for step in range(1, n_steps + 1):
        theta = adam_step(theta, curvatures * theta, state, step, eta)
    return theta


rows, adam_points = [], []
for ratio in [25, 100, 400]:
    valley = torch.tensor([float(ratio), 1.0])
    best_eta = 0.95 * 2 / ratio  # 95% of the limit
    descent_point = final_point_gradient_descent(valley, best_eta)
    adam_point = final_point_adam(valley, 0.1)
    adam_points.append(adam_point)
    rows.append(
        {
            "steep / flat": ratio,
            "gradient descent: η": best_eta,
            "loss after 60 steps": 0.5 * (valley * descent_point**2).sum().item(),
            "Adam: loss after 60 steps": 0.5 * (valley * adam_point**2).sum().item(),
        }
    )
table(pd.DataFrame(rows), digits=4)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">steep / flat</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">gradient descent: η</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">loss after 60 steps</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Adam: loss after 60 steps</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0760</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0006</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0101</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0190</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8007</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0273</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">400</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0047</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.5187</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0958</td></tr></tbody></table></div>

```python
same_path = all(torch.allclose(point, adam_points[0], atol=1e-5) for point in adam_points)
print("Adam ends at the same point in all three valleys:", same_path)
```

<pre class="tfs-printed" markdown="0"><code>Adam ends at the same point in all three valleys: True</code></pre>

Если овраг вытянут умеренно, хорошо настроенный градиентный спуск даже впереди. Но чем больше разница в крутизне, тем безнадёжнее он отстаёт, а Adam во всех трёх оврагах приходит в одну и ту же точку.

Градиент по каждой координате Adam делит на его обычную величину, поэтому, сколько ни растягивай ландшафт в одну сторону, для него ничего не меняется. У функции потерь трансформера миллионы направлений, и кривизны их различаются на порядки. Потому трансформеры и обучают с Adam: простого градиентного спуска для такого ландшафта мало.

### Расписание скорости обучения
{: id="the-learning-rate-schedule"}

Скорость обучения $$\eta_t$$ тоже не стоит на месте, в статье она меняется с каждым шагом:

$$\eta_t = d_{\text{model}}^{-0{,}5} \cdot \min\!\big(t^{-0{,}5},\ t \cdot t_{\text{разогрев}}^{-1{,}5}\big).$$

Первые $$t_{\text{разогрев}}$$ шагов в формуле меньше второй член, и скорость растёт от нуля по прямой. Это **разогрев** (warm-up). Потом меньше становится первый, и скорость убывает как $$1/\sqrt{t}$$: чем ближе модель к хорошему решению, тем осторожнее шаги.

Два члена сравниваются на вершине, при $$t = t_{\text{разогрев}}$$, а множитель $$d_{\text{model}}^{-0{,}5}$$ делает шаги тем мельче, чем шире модель. Наше обучение длится `EPOCHS` проходов по данным, и в каждой эпохе `len(train_batches)` шагов:

```python
def learning_rate(step, d_model=256, warmup=4_000):
    step = max(step, 1)  # step 0 would divide by zero
    return d_model**-0.5 * min(step**-0.5, step * warmup**-1.5)


WARMUP = 4_000
EPOCHS = 20 if not SMOKE else 1  # the length of the training run in section 7
total_steps = EPOCHS * len(train_batches)

steps = np.arange(1, total_steps + 1)
fig, ax = plt.subplots(figsize=(6.4, 3))
ax.plot(steps, [learning_rate(s, warmup=WARMUP) for s in steps], color=COLORS["enc"])
warmup_end = min(WARMUP, total_steps)
ax.axvspan(0, warmup_end, color=COLORS["enc"], alpha=0.08)
ax.text(warmup_end / 2, 0.0001, "warm-up", ha="center", fontsize=9, color=COLORS["enc"])
for epoch in range(1, EPOCHS + 1):
    ax.axvline(epoch * len(train_batches), color=COLORS["line"], linewidth=0.6)
ax.set_xlabel("step (thin lines: ends of epochs)")
ax.set_ylabel("learning rate")
ax.set_title("Warm up, then decay")
plt.show()

peak = learning_rate(WARMUP, warmup=WARMUP)
print("peak learning rate:", f"{peak:.2e}", "at step", WARMUP)
print("warm-up lasts", round(WARMUP / len(train_batches), 1), "epochs of", EPOCHS)
```

<img class="tfs-output" src="/assets/posts/tfs/03/ru/output-07.png" alt="Сначала разогрев, потом спад. Скорость обучения растёт по прямой почти до 0,001 к шагу 4000, а потом плавно убывает примерно до 0,0005" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>peak learning rate: 9.88e-04 at step 4000
warm-up lasts 4.9 epochs of 20</code></pre>

Зачем начинать медленно? Поначалу скользящее среднее $$v$$ видело всего несколько градиентов и об их обычной величине судит плохо, поэтому некоторые шаги Adam выходят непомерно большими<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Liu, L. et al. (2020). On the Variance of the Adaptive Learning Rate and Beyond. ICLR. Why Adam needs a warm-up.">3</a>]</sup>.

А у трансформера, в котором, как у нас, нормализация стоит после остаточной связи, при инициализации особенно велики градиенты возле выхода<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Xiong, R. et al. (2020). On Layer Normalization in the Transformer Architecture. ICML. Why post-norm Transformers do.">4</a>]</sup>. Большие шаги в самом начале могут забросить веса туда, откуда обучение уже не выберется.

Верить на слово не будем. Обучим две копии модели, каждую полторы тысячи шагов и с одной и той же наибольшей скоростью, только одну с разогревом, а другую без. Сначала напишем детали шага обучения, они же понадобятся в разделе 7:

```python
CONFIG = {  # the model of lesson 2
    "vocab_size": VOCAB_SIZE,
    "d_model": 256,
    "n_heads": 4,
    "d_ff": 1024,
    "n_layers": 3,
    "dropout": 0.1,
    "pad_id": PAD,
}


def new_model():
    return Transformer(**CONFIG).to(device)


def adam(model):
    # the learning rate is set before every step, from the schedule
    return torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
```

Потеря одного батча считается, как в разделе 4, и усредняется по всем его настоящим целевым токенам:

```python
def batch_loss(model, batch):
    src_ids, tgt_in, tgt_out = (t.to(device) for t in batch)
    logits = model(src_ids, tgt_in).float()  # the loss in float32 (section 6)
    flat_logits = logits.reshape(-1, VOCAB_SIZE)
    targets = tgt_out.reshape(-1)
    return F.cross_entropy(flat_logits, targets, ignore_index=PAD, label_smoothing=EPSILON)
```

Сам цикл обучения делает `n_steps` шагов по батчам в перемешанном порядке и возвращает потерю на каждом. Устроен шаг в точности как на картинке из раздела 2.

```python
def train_steps(model, optimizer, schedule, n_steps, first_step=1, use_amp=True, clip=1.0):
    use_amp = use_amp and device == "cuda"
    scaler = torch.amp.GradScaler(device, enabled=use_amp)
    model.train()
    losses = []
    while len(losses) < n_steps:
        order = list(range(len(train_batches)))
        random.shuffle(order)  # a new order on every pass over the data
        for index in order:
            for group in optimizer.param_groups:
                group["lr"] = schedule(first_step + len(losses))

            with torch.autocast(device, dtype=torch.float16, enabled=use_amp):
                loss = batch_loss(model, train_batches[index])

            optimizer.zero_grad()
            scaler.scale(loss).backward()  # gradients of the scaled loss (section 6)
            scaler.unscale_(optimizer)  # back to their true size before clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            scaler.step(optimizer)
            scaler.update()

            losses.append(loss.item())
            if len(losses) == n_steps:
                break
    return losses
```

Почти всё в `train_steps` знакомо вам по разделу 2, кроме строк с `autocast` и `scaler`. До них очередь дойдёт в разделе 6.

Чтобы судить о результатах, нужна точка отсчёта. Представьте модель, которая вовсе не смотрит на предложение и всегда выдаёт одно и то же распределение: с какой частотой каждый токен встречается в правильных ответах обучающей части. Если модель ничего сверх этого не узнала, потеря у неё вот такая:

```python
counts = torch.zeros(VOCAB_SIZE)
for _, _, tgt_out in train_batches:
    counts += torch.bincount(tgt_out[tgt_out != PAD], minlength=VOCAB_SIZE)
frequencies = (counts + 1) / (counts + 1).sum()  # +1 to every count: no probability is 0
log_f = frequencies.log()

# the smoothed loss of always predicting the frequencies:
# 1 - eps of the target on the right token, eps spread evenly over all of them
right_part = -(counts * log_f).sum() / counts.sum()
spread_part = -log_f.mean()
frequency_only = (1 - EPSILON) * right_part + EPSILON * spread_part
frequency_only = frequency_only.item()
print("smoothed loss of predicting only the token frequencies:", round(frequency_only, 2))
```

<pre class="tfs-printed" markdown="0"><code>smoothed loss of predicting only the token frequencies: 6.96</code></pre>

Вершину скорости для опыта возьмём повыше, чтобы разница бросалась в глаза:

```python
PEAK = 3e-3
EXPERIMENT_STEPS = 1_500 if not SMOKE else 10
experiments = {
    "no warm-up": lambda step: PEAK,
    "warm-up over 1 000 steps": lambda step: PEAK * min(1.0, step / 1_000),
}

curves = {}
for name, schedule in experiments.items():
    torch.manual_seed(SEED)  # the same starting weights for both
    model = new_model()
    curves[name] = train_steps(model, adam(model), schedule, EXPERIMENT_STEPS)

fig, ax = plt.subplots(figsize=(6.4, 3.2))
for (name, losses), color in zip(curves.items(), [COLORS["dec"], COLORS["enc"]]):
    smooth = pd.Series(losses).rolling(25, min_periods=1).mean()  # average out the noise
    ax.plot(smooth, color=color, label=name)
ax.axhline(frequency_only, color=COLORS["muted"], linestyle=(0, (3, 3)), linewidth=1)
label = "knows only the token frequencies"
x, y = EXPERIMENT_STEPS * 0.98, frequency_only + 0.45  # above the line, clear of the curves
ax.text(x, y, label, ha="right", va="bottom", fontsize=9)
ax.set_xlabel("step")
ax.set_ylabel("training loss (smoothed)")
ax.set_title("The same peak learning rate, with and without warm-up")
ax.legend()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/03/ru/output-08.png" alt="Без разогрева модель застревает у самого старта. Наибольшая скорость обучения в обоих случаях одна и та же. Без разогрева потеря останавливается около 7, у пунктира, которым отмечена модель, знающая одни частоты токенов. С разогревом за полторы тысячи шагов она опускается примерно до 3" loading="lazy">

<p class="takeaway" markdown="1">С разогревом потеря уверенно падает, а без него застревает возле пунктира на отметке 6,96, где модель знает немногим больше того, какие токены встречаются часто.</p>

Модель та же, данные те же, наибольшая скорость обучения та же, отличается только первая тысяча шагов. Без разогрева первые шаги на полной скорости забрасывают веса туда, откуда модель не возвращается. В настоящем обучении разогрев будет длиннее, а вершина ниже, но нужен он по той же причине, которую вы сейчас видели.

Последняя страховка — **обрезка градиента** (gradient clipping), за неё отвечает строка с `clip_grad_norm_`. Если длина всего вектора градиента, взятого сразу по всем весам модели, превышает предел $$c$$, вектор укорачивают до этого предела:

$$g \leftarrow g \cdot \min\!\left(1, \frac{c}{\lVert g \rVert}\right).$$

Направление остаётся прежним, укорачивается только редкий непомерно большой шаг<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Pascanu, R., Mikolov, T., Bengio, Y. (2013). On the difficulty of training recurrent neural networks. ICML. Gradient clipping.">5</a>]</sup>. В статье 2017 года об обрезке ни слова, но с тех пор она вошла в обычные рецепты обучения, и предел $$c = 1$$ берут часто.

## 6. Половинная точность и потерянные градиенты
{: id="6-half-precision"}

С 16-битными числами видеокарта считает гораздо быстрее, чем с привычными 32-битными. Данных из памяти приходится возить вдвое меньше, а в T4 есть ещё и особые блоки (tensor cores), построенные для перемножения 16-битных матриц. Платят за это диапазоном и точностью:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/03/ru/formats-light.png" width="760" alt="Три способа записать число. Раскладка битов во float32, bfloat16 и float16, а под каждой самое большое число и самое маленькое нормализованное, то есть записанное с полной точностью. У float16 на порядок отведено всего 5 бит, поэтому диапазон у него гораздо уже" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/03/ru/formats-dark.png" width="760" alt="Три способа записать число. Раскладка битов во float32, bfloat16 и float16, а под каждой самое большое число и самое маленькое нормализованное, то есть записанное с полной точностью. У float16 на порядок отведено всего 5 бит, поэтому диапазон у него гораздо уже" loading="lazy">

На точность float16 отводит 10 бит, и активациям и весам в матричном произведении этого хватает с избытком. Зато на порядок остаётся всего 5. Чисел больше 65 504 у него нет, ниже $$2^{-14} \approx 6 \cdot 10^{-5}$$ точность начинает таять, а ниже $$2^{-24} \approx 6 \cdot 10^{-8}$$ нет ничего, кроме нуля. Градиент, округлённый до нуля, ничему не научит:

```python
tiny_gradient = torch.tensor(1e-8)
print("in float16:", tiny_gradient.half().item())
print("times 65 536, in float16:", (tiny_gradient * 65_536).half().item())
```

<pre class="tfs-printed" markdown="0"><code>in float16: 0.0
times 65 536, in float16: 0.0006551742553710938</code></pre>

Неужели настоящие градиенты такие маленькие? Возьмём модель из опыта с разогревом после всех её 1500 шагов, посчитаем на одном батче градиенты всех весов с полной точностью float32 и посмотрим, куда они попадают на шкале float16:

```python
model.train()
model.zero_grad()
batch_loss(model, train_batches[0]).backward()
gradients = torch.cat([w.grad.flatten() for w in model.parameters()]).abs().cpu()
gradients = gradients[gradients > 0]  # the logarithm needs positive numbers

SCALE = 2**16
zero_in_float16 = 2.0**-24  # below this, float16 rounds to 0
imprecise_in_float16 = 2.0**-14  # below this, float16 loses precision
```

```python
fig, ax = plt.subplots(figsize=(6.4, 3.2))
bins = np.linspace(-12, 4, 100)
raw = gradients.log10().numpy()
scaled = (gradients * SCALE).log10().numpy()
ax.hist(raw, bins=bins, color=COLORS["data"], alpha=0.85, label="gradients")
ax.hist(scaled, bins=bins, histtype="step", color=COLORS["enc"], label="× 65 536")
below_legend = 0.68  # the lines stop under the legend
zero = math.log10(zero_in_float16)
ax.axvline(zero, ymax=below_legend, color=COLORS["dec"], label="float16: 0 to the left")
imprecise = math.log10(imprecise_in_float16)
label = "float16: imprecise to the left"
ax.axvline(imprecise, ymax=below_legend, color=COLORS["dec"], ls=(0, (3, 3)), label=label)
ax.set_ylim(top=ax.get_ylim()[1] * 1.45)  # room for the legend above the bars
ax.set_xlabel("log₁₀ |gradient|")
ax.set_ylabel("weights")
ax.set_title("Gradients on float16's scale")
ax.legend(fontsize=8, loc="upper center", ncol=2)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/03/ru/output-09.png" alt="Большая часть градиентов для float16 мелковата. Левее сплошной черты он округлил бы их до нуля, левее пунктира потерял бы точность. После умножения на 65 536 вся гистограмма сдвигается вправо, в рабочий диапазон" loading="lazy">

```python
below_zero = (gradients < zero_in_float16).float().mean().item()
below_precise = (gradients < imprecise_in_float16).float().mean().item()
after_scaling = (gradients * SCALE < zero_in_float16).float().mean().item()
print(f"gradients float16 would round to 0:    {below_zero:.2%}")
print(f"gradients where float16 loses precision: {below_precise:.1%}")
print(f"rounded to 0 after scaling by 65 536:  {after_scaling:.4%}")
```

<pre class="tfs-printed" markdown="0"><code>gradients float16 would round to 0:    4.23%
gradients where float16 loses precision: 74.2%
rounded to 0 after scaling by 65 536:  0.0016%</code></pre>

<p class="takeaway" markdown="1">Во float16 точность потеряли бы 74,2 % градиентов, считая и те 4,23 %, которые исчезли бы начисто.</p>

Выручает умножение. Если умножить функцию потерь на $$2^{16}$$, на то же число умножится каждый градиент (так устроено дифференцирование сложной функции, оно линейно). Вся гистограмма сдвинется вправо, и почти все градиенты попадут в рабочий диапазон.

Вместе это называется **смешанной точностью** (mixed precision)<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Micikevicius, P. et al. (2018). Mixed Precision Training. ICLR.">6</a>]</sup>. Матричные произведения под `torch.autocast` считаются во float16, а веса и чувствительные операции (softmax, функция потерь) остаются во float32. Дополняет её **масштабирование функции потерь** (loss scaling): перед обратным проходом потерю умножают на большое число, а перед шагом оптимизатора на это же число делят градиенты.

Умножает и делит `GradScaler`, он же подбирает множитель. Пока всё идёт хорошо, множитель растёт, а стоит какому-нибудь градиенту переполниться, как шаг пропускается и множитель уменьшается. В `train_steps` за это отвечают строки с `autocast` и `scaler`.

Много ли мы выиграли? Засечём время нескольких шагов в обоих вариантах:

```python
TIMING_STEPS = 40 if not SMOKE else 3
timings = {}
for name, use_amp in [("float32", False), ("mixed precision", True)]:
    torch.manual_seed(SEED)
    model = new_model()
    optimizer = adam(model)
    train_steps(model, optimizer, lambda step: 5e-4, 5, use_amp=use_amp)  # warm the GPU up
    if device == "cuda":
        torch.cuda.synchronize()  # wait for the GPU to finish before reading the clock
    start = time.perf_counter()
    train_steps(model, optimizer, lambda step: 5e-4, TIMING_STEPS, use_amp=use_amp)
    if device == "cuda":
        torch.cuda.synchronize()
    timings[name] = (time.perf_counter() - start) / TIMING_STEPS

speedup = timings["float32"] / timings["mixed precision"]
for name, seconds in timings.items():
    print(f"{name}: {seconds * 1000:.0f} ms per step")
print(f"mixed precision is {speedup:.1f} times faster")
```

<pre class="tfs-printed" markdown="0"><code>float32: 141 ms per step
mixed precision: 69 ms per step
mixed precision is 2.0 times faster</code></pre>

## 7. Двадцать эпох обучения
{: id="7-training"}

Детали готовы, пора собрать их вместе: расписание из статьи, разогрев в `WARMUP` шагов, сглаживание меток и смешанную точность. После каждой эпохи, то есть одного прохода по всем батчам, цикл делает три вещи: измеряет обычную перекрёстную энтропию на валидационной части, сохраняет веса, если лучших ещё не было, и переводит несколько пробных предложений, чтобы мы видели, как модель учится.

```python
@torch.no_grad()
def validation_loss(model):
    model.eval()
    total, count = 0.0, 0
    for src_ids, tgt_in, tgt_out in valid_batches:
        src_ids, tgt_in, tgt_out = src_ids.to(device), tgt_in.to(device), tgt_out.to(device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            logits = model(src_ids, tgt_in)
        flat = logits.reshape(-1, VOCAB_SIZE).float()
        loss = F.cross_entropy(flat, tgt_out.reshape(-1), ignore_index=PAD, reduction="sum")
        total += loss.item()
        count += int((tgt_out != PAD).sum())
    return total / count  # plain cross-entropy per target token


@torch.no_grad()
def translate_greedy(model, sentence, max_tokens=60):
    model.eval()
    src_ids = torch.tensor([tokenizer.encode(sentence).ids], device=device)
    memory = model.encode(src_ids)
    written = [BOS]
    for _ in range(max_tokens):
        tgt = torch.tensor([written], device=device)
        next_id = model.decode(tgt, memory, src_ids)[0, -1].argmax().item()
        if next_id == EOS:
            break
        written.append(next_id)
    return tokenizer.decode(written[1:])


EN_EXAMPLE = "The researcher said she was exhausted."
PROBES = [EN_EXAMPLE, "Tom forgot to lock the door.", "I can't believe you did that."]
```

Запускаем `EPOCHS` эпох с расписанием из статьи. На каждую цикл печатает по строке, где среди прочего стоят потеря на валидации и минуты с начала обучения, сохраняет веса, если они пока лучшие, и переводит три пробных предложения. Эта ячейка в уроке самая долгая, чай успеет и завариться, и остыть.

```python
CHECKPOINT = WORK_DIR / "transformer.pt"

torch.manual_seed(SEED)
random.seed(SEED)
model = new_model()
optimizer = adam(model)

def schedule(step):
    return learning_rate(step, warmup=WARMUP)


history = []
best = float("inf")
steps_done = 0
start = time.perf_counter()
for epoch in range(1, EPOCHS + 1):
    n_steps = len(train_batches)  # one epoch
    losses = train_steps(model, optimizer, schedule, n_steps, first_step=steps_done + 1)
    steps_done += len(losses)

    record = {
        "epoch": epoch,
        "step": steps_done,
        "training loss": float(np.mean(losses)),
        "validation loss": validation_loss(model),
        "minutes": (time.perf_counter() - start) / 60,
    }
    for probe in PROBES:
        record[probe] = translate_greedy(model, probe)
    history.append(record)

    if record["validation loss"] < best:
        best = record["validation loss"]
        torch.save(model.state_dict(), CHECKPOINT)
    print(
        f"epoch {epoch:2d}  training {record['training loss']:.3f}  "
        f"validation {record['validation loss']:.3f}  {record['minutes']:.1f} min"
    )
```

<pre class="tfs-printed" markdown="0"><code>epoch  1  training 6.488  validation 4.497  0.9 min
epoch  2  training 4.501  validation 2.912  1.9 min
epoch  3  training 3.514  validation 2.137  2.9 min
epoch  4  training 3.008  validation 1.724  3.8 min
epoch  5  training 2.754  validation 1.550  4.7 min
epoch  6  training 2.582  validation 1.424  5.7 min
epoch  7  training 2.447  validation 1.292  6.6 min
epoch  8  training 2.351  validation 1.237  7.6 min
epoch  9  training 2.283  validation 1.189  8.5 min
epoch 10  training 2.228  validation 1.169  9.5 min
epoch 11  training 2.185  validation 1.157  10.4 min
epoch 12  training 2.149  validation 1.134  11.4 min
epoch 13  training 2.117  validation 1.114  12.3 min
epoch 14  training 2.092  validation 1.109  13.3 min
epoch 15  training 2.068  validation 1.091  14.2 min
epoch 16  training 2.047  validation 1.075  15.2 min
epoch 17  training 2.029  validation 1.083  16.1 min
epoch 18  training 2.013  validation 1.084  17.0 min
epoch 19  training 1.998  validation 1.067  18.0 min
epoch 20  training 1.984  validation 1.063  18.9 min</code></pre>

Перекрёстная энтропия — число малопонятное, зато у экспоненты от неё смысл самый наглядный. Называют её **перплексией**, и показывает она, между сколькими равновероятными токенами модель в среднем колеблется, выбирая следующий.

```python
print("best validation loss:", round(best, 3))
print("perplexity:", round(math.exp(best), 2))
```

<pre class="tfs-printed" markdown="0"><code>best validation loss: 1.063
perplexity: 2.9</code></pre>

```python
history_table = pd.DataFrame(history)

epochs = history_table.epoch
fig, ax = plt.subplots(figsize=(6.4, 3.4))
training, validation = history_table["training loss"], history_table["validation loss"]
ax.plot(epochs, training, marker="o", color=COLORS["enc"], label="training, smoothed")
ax.plot(epochs, validation, marker="o", color=COLORS["dec"], label="validation, plain")
ax.axhline(floor, color=COLORS["muted"], linestyle=(0, (3, 3)), linewidth=1)
# the label goes under the line at the left, where no curve passes
ax.text(1, floor - 0.08, "floor of the smoothed loss", va="top", fontsize=9)
ax.set_xlabel("epoch")
ax.set_ylabel("loss")
ax.set_title("Training")
ax.legend()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/03/ru/output-10.png" alt="Потеря на обучении и на валидации по эпохам. Обе кривые сначала круто падают, а потом выравниваются, сглаженная обучающая около 2, обычная валидационная чуть выше 1, под пунктиром, который отмечает нижний предел сглаженной потери" loading="lazy">

Несколько первых эпох потеря на валидации летит вниз, а потом почти останавливается. Большую часть того, чему Tatoeba способна научить эту модель, она усваивает рано.

Кривая обучения лежит *выше* валидационной, будто чужие предложения даются модели легче собственных. Ошибки тут нет. Потерю на обучении измеряют со сглаживанием меток, которое не пускает её ниже пунктира, и с дропаутом, который на каждом шаге отключает десятую часть модели.

Обычную перекрёстную энтропию показывает только валидационная кривая. Пунктир ей не указ, и с седьмой эпохи она уходит под него.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Модель учат на одном числе, а судят о ней по другому. Сравнивайте только сравнимое.
</div>

Потеря падает, а что с переводами? Вот пробные предложения после разных эпох:

```python
shown_epochs = [1, 2, 3, 5, 10, EPOCHS]
progress = history_table[history_table.epoch.isin(shown_epochs)]
table(progress[["epoch", *PROBES]])
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">epoch</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">The researcher said she was exhausted.</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Tom forgot to lock the door.</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">I can&#x27;t believe you did that.</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">С С очень очень очень</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том хотел дверь.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я не могу это это это.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Корррр, что она сказала.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том забыл, чтобы я забыл дверь.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я не могу, что ты это сделал.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Старрр сказала, что она измер.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том забыл запереть дверь.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Не могу поверить, что ты это сделал.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мерник сказал, что она изможён.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том забыл запереть дверь.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я не могу поверить, что ты это сделал.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследование сказал, что она измощена.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том забыл запереть дверь.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Не могу поверить, что ты это сделал.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователи сказали, что она измотанная.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том забыл запереть дверь.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Поверить не могу, что ты это сделал.</td></tr></tbody></table></div>

После первой эпохи модель нанизывает частые слова и заедает, как старая пластинка. Через несколько эпох житейские предложения получаются правильно и больше не портятся.

Наше предложение тоже исправляется, от бессмыслицы оно доходит до почти правильного русского. Но верного перевода так и нет: исследователь ни разу не становится женщиной. Почему, выясним в разделе 10.

## 8. Жадность и лучевой поиск
{: id="8-decoding-by-search"}

Для любого английского предложения и любого начала русского перевода обученная модель выдаёт вероятность каждого возможного следующего токена. Нам же нужно предложение целиком, и путь от одного к другому не так безобиден, как кажется.

При обучении декодер всегда читал правильное начало русского перевода. Когда же он переводит сам, он читает собственный текст, и ранняя ошибка становится прошлым, на которое опирается каждое следующее слово. Вот подлинный случай из практики переводчика, с которым мы будем соревноваться:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/03/ru/exposure-light.png" width="760" alt="При обучении декодер читает готовый ответ, а при переводе свои же догадки. opus-mt-en-ru пишет «Исследователь сказал, что она устала». Первое слово вышло мужского рода, и глагол согласован с ошибкой" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/03/ru/exposure-dark.png" width="760" alt="При обучении декодер читает готовый ответ, а при переводе свои же догадки. opus-mt-en-ru пишет «Исследователь сказал, что она устала». Первое слово вышло мужского рода, и глагол согласован с ошибкой" loading="lazy">

Первое слово вышло мужского рода, и глагол послушно согласовался с ним. По-русски фраза безупречна, только говорит она о другом: мужчина сообщил, что какая-то женщина устала. Английское предложение естественнее всего понять как рассказ об одном человеке, в русском же их непременно двое.

Возьмём лучшую модель из нашего обучения и самый простой способ, **жадное декодирование**, которое на каждом шаге берёт один самый вероятный токен. Рядом с каждым переводом напечатаем его **оценку** (score), логарифм вероятности, которую модель даёт всему предложению, $$\log P(\mathbf{y} \mid \mathbf{x}) = \sum_t \log p(y_t \mid y_{<t}, \mathbf{x})$$. Это сумма логарифмов вероятностей его токенов, и чем предложение вероятнее, тем она ближе к 0.

```python
model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
model.eval()


@torch.no_grad()
def sentence_score(model, sentence, translation):
    src_ids = torch.tensor([tokenizer.encode(sentence).ids], device=device)
    ids = tokenizer.encode(translation).ids
    tgt_in = torch.tensor([[BOS] + ids], device=device)
    tgt_out = torch.tensor([ids + [EOS]], device=device)
    log_probs = model(src_ids, tgt_in).float().log_softmax(dim=-1)[0]  # (T, |V|)
    positions = torch.arange(len(ids) + 1)
    # at every position, the log-probability of the token that comes next; <eos> included
    return log_probs[positions, tgt_out[0]].sum().item()


MINIMAL_PAIRS = [
    "The researcher said she was exhausted.",
    "The researcher said he was exhausted.",
    "The teacher said she was tired.",
    "The teacher said he was tired.",
    "My neighbour said she was busy.",
    "My neighbour said he was busy.",
]

rows = []
for sentence in MINIMAL_PAIRS:
    translation = translate_greedy(model, sentence)
    score = sentence_score(model, sentence, translation)
    rows.append({"English": sentence, "greedy": translation, "score": score})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">greedy</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">score</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The researcher said she was exhausted.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователи сказали, что она измотанная.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-4.40</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The researcher said he was exhausted.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователи сказали, что он измотан.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-3.02</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The teacher said she was tired.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Учитель сказал, что она устала.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-0.76</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The teacher said he was tired.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Учитель сказал, что он устал.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1.43</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">My neighbour said she was busy.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой сосед сказал, что она занята.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1.58</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">My neighbour said he was busy.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой сосед сказал, что занят.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">-1.47</td></tr></tbody></table></div>

Местоимение и слова после него исправно следуют за английским. На месте *she* стоит *она* с женской формой, на месте *he* стоит *он* или одно мужское *занят* (по-русски местоимение здесь часто опускают). А начало предложения на местоимение и не оглядывается: что бы ни стояло в английском, по-русски говорит мужчина или сразу несколько человек.

У предложений об учителе и соседе, простых и частых в наших данных, оценки намного ближе к 0, чем у предложений об исследователе, потому что слово это редкое. Запомните эти наблюдения, они пригодятся в разделе 10.

Жадность недальновидна. Каждый токен жадное декодирование выбирает раз и навсегда, а между тем самый вероятный следующий токен не всегда открывает самое вероятное предложение:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/03/ru/beam-toy-light.png" width="760" alt="Жадный выбор хватает лучший первый токен и проигрывает в целом. На игрушечной модели жадное декодирование берёт самый вероятный первый токен A, за ним лучшее продолжение x и получает вероятность 0,20. Лучевой поиск оставляет два лучших первых токена и находит B, а за ним z с вероятностью 0,36" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/03/ru/beam-toy-dark.png" width="760" alt="Жадный выбор хватает лучший первый токен и проигрывает в целом. На игрушечной модели жадное декодирование берёт самый вероятный первый токен A, за ним лучшее продолжение x и получает вероятность 0,20. Лучевой поиск оставляет два лучших первых токена и находит B, а за ним z с вероятностью 0,36" loading="lazy">

**Лучевой поиск** (beam search) вместо одного начала перевода хранит $$k$$ самых вероятных, они и называются лучами. На каждом шаге он продолжает каждое из них всеми возможными токенами, оценивает все $$k \cdot \lvert\mathcal{V}\rvert$$ кандидатов по суммарному логарифму вероятности и оставляет $$k$$ лучших. Кандидат, который закончился на `<eos>`, готов, и его откладывают в сторону. При $$k = 1$$ получается жадное декодирование. Будь $$k$$ равно числу всех возможных предложений, поиск непременно нашёл бы самый вероятный перевод, но цена была бы немыслимой. К счастью, уже горстка лучей ловит большинство случаев, в которых жадность подводит.

Без одной поправки, впрочем, не обойтись.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Ловушка</p>

Каждый токен умножает вероятность на число меньше 1, поэтому у длинных предложений оценка, как правило, ниже. Если за лучевым поиском не присматривать, он предпочтёт переводы, которые рано обрываются.
</div>

Обычно оценку делят на **штраф за длину** (length penalty)<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Wu, Y. et al. (2016). Google&#x27;s Neural Machine Translation System. The length penalty.">7</a>]</sup>,

$$\operatorname{lp}(\mathbf{y}) = \left(\frac{5 + \lvert\mathbf{y}\rvert}{6}\right)^{\alpha},$$

который растёт вместе с длиной $$\lvert\mathbf{y}\rvert$$. При $$\alpha = 0$$ он выключен, а в статье 2017 года взяли $$\alpha = 0{,}6$$ и $$k = 4$$.

```python
def length_penalty(length, alpha=0.6):
    return ((5 + length) / 6) ** alpha
```

Поиск ведёт два списка. В одном лежат лучи, то есть токены и их суммарный логарифм вероятности, в другом готовые переводы. На каждом шаге все лучи уходят в декодер одним батчем:

```python
@torch.no_grad()
def beam_search(model, sentence, beam_size=4, alpha=0.6, max_tokens=60, trace=None):
    model.eval()
    src_ids = torch.tensor([tokenizer.encode(sentence).ids], device=device)
    memory = model.encode(src_ids)
    beams = [([BOS], 0.0)]  # (tokens so far, their total log-probability)
    finished = []

    for _ in range(max_tokens):
        k = len(beams)
        tgt = torch.tensor([tokens for tokens, _ in beams], device=device)  # one batch
        scores = model.decode(tgt, memory.expand(k, -1, -1), src_ids.expand(k, -1))[:, -1]
        log_probs = scores.float().log_softmax(dim=-1)  # (k, |V|)

        candidates = []
        for (tokens, total), row in zip(beams, log_probs):
            top = row.topk(beam_size)  # more than beam_size per beam can never survive
            for log_p, token_id in zip(top.values.tolist(), top.indices.tolist()):
                candidates.append((tokens + [token_id], total + log_p))
        candidates.sort(key=lambda candidate: candidate[1], reverse=True)  # best first

        beams = []
        for tokens, total in candidates:
            if tokens[-1] == EOS:
                finished.append((tokens, total))
            else:
                beams.append((tokens, total))
            if len(beams) == beam_size:
                break
        if trace is not None:
            trace.append([(tokenizer.decode(tokens[1:]), total) for tokens, total in beams])
        if len(finished) >= beam_size:
            break

    def normalized(candidate):
        tokens, total = candidate
        return total / length_penalty(len(tokens) - 1, alpha)  # length without <bos>

    best_tokens, _ = max(finished or beams, key=normalized)
    return tokenizer.decode(best_tokens[1:])  # decode drops <eos>
```

Проследим, как на нашем предложении за первые шаги вырастают четыре луча. Под каждым началом перевода стоит его суммарный логарифм вероятности, лидер шага закрашен.

```python
trace = []
beam = beam_search(model, EN_EXAMPLE, trace=trace)

rows, totals, labels = [], [], []
for step in range(min(7, len(trace))):
    rows.append([text for text, _ in trace[step]])
    totals.append([f"{total:.2f}" for _, total in trace[step]])
    labels.append(f"step {step + 1}")

def is_leader(row, col, text):
    return col == 0  # the best partial translation of each step


token_chips(rows, ids=totals, labels=labels, strong=is_leader, mark_spaces=False, size=10)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/03/ru/output-11.png" alt="Четыре луча за первые семь шагов. На пятом шаге вперёд выходит «Исследователи» и больше не уступает первого места, а «Исследователь» держится следом" loading="lazy">

```python
print("greedy:     ", translate_greedy(model, EN_EXAMPLE))
print("beam search:", beam)
```

<pre class="tfs-printed" markdown="0"><code>greedy:      Исследователи сказали, что она измотанная.
beam search: Исследователи сказали, что она измотанная.</code></pre>

На каждом шаге остаются четыре начала перевода, выстроенные по суммарному логарифму вероятности, который с каждым новым токеном может только убывать. Отстающие хранят другие возможности, между которыми выбирает поиск: другое число подлежащего, другую форму глагола, а порой и несуществующее слово, которое вскоре теряет места и выбывает.

Множественное число *Исследователи* рано вырывается вперёд и первенства не уступает, поэтому на нашем предложении лучевой поиск приходит туда же, куда и жадное декодирование. Единственное число, *Исследователь*, так и бежит вторым. На других предложениях, бывает, отстающий обгоняет лидера, и сравнение ниже это покажет.

Сравним два способа на валидационных предложениях. Часто ли лучевой поиск меняет перевод и вправду ли модель считает его выбор более вероятным? Ведь самое вероятное он и ищет.

```python
n_sample = 150 if not SMOKE else 5
sample_pairs = valid.drop_duplicates("en").sample(n_sample, random_state=SEED)

rows = []
start = time.perf_counter()
for en, ru in zip(sample_pairs.en, sample_pairs.ru):
    greedy = translate_greedy(model, en)
    beam = beam_search(model, en)
    rows.append(
        {
            "English": en,
            "reference": ru,
            "greedy": greedy,
            "beam": beam,
            "greedy score": sentence_score(model, en, greedy),
            "beam score": sentence_score(model, en, beam),
        }
    )
decoded = pd.DataFrame(rows)
seconds = round(time.perf_counter() - start)
print("decoded", len(decoded), "sentences twice in", seconds, "s")

changed = decoded[decoded.greedy != decoded.beam]
print(f"beam search changed {len(changed)} of {len(decoded)} translations")
print("average score, greedy:", round(decoded["greedy score"].mean(), 3))
print("average score, beam:  ", round(decoded["beam score"].mean(), 3))
table(changed[["English", "reference", "greedy", "beam"]].head(6))
```

<pre class="tfs-printed" markdown="0"><code>decoded 150 sentences twice in 14 s
beam search changed 35 of 150 translations
average score, greedy: -2.965
average score, beam:   -2.551</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">reference</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">greedy</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">beam</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">But father, what if something happens to you?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Но, отец, а если с тобой что-то случится?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">А отец, что с тобой происходит?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Но отец, что с тобой происходит?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom sang and Mary danced.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том пел, а Мария танцевала.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том пел, а Мэри танцевала.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том пел и Мэри танцевали.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Do you have a Twitter account?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У тебя есть аккаунт в Твиттере?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У тебя есть аккаунт в Твитте?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У тебя есть аккаунт в Твиттере?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom is only bluffing.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том всего лишь блефует.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том всего лишь блефует.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том лишь блефует.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">He took off his coat and put it on again.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Он снял своё пальто и снова надел его.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Он снял пальто и снова его надел.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Он снял пальто и снова надел его.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">We do need you.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты нам очень нужен.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты нам действительно нужен.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Вы нам действительно нужны.</td></tr></tbody></table></div>

<p class="takeaway" markdown="1">Лучевой поиск меняет 35 переводов из 150, а средняя оценка, которую переводам даёт модель, поднимается с −2,965 до −2,551. Этого он и добивается.</p>

Стали ли от этого лучше сами *переводы* — вопрос отдельный, и решать его надо по каждому предложению. Этим займётся четвёртый урок с метриками, которые сравнивают переводы с образцами.

## 9. Перевод по жребию
{: id="9-decoding-by-sampling"}

Поиск находит один-единственный, самый вероятный ответ. Для перевода это то, что нужно, а для чат-модели и вообще для любого свободного текста не годится. Самое вероятное продолжение беседы пресно, к тому же на длинном свободном тексте лучевой поиск, как давно известно, начинает повторять сам себя<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Holtzman, A., Buys, J., Du, L., Forbes, M., Choi, Y. (2020). The Curious Case of Neural Text Degeneration. ICLR. Top-p sampling.">8</a>]</sup>.

Поэтому такие модели **сэмплируют**: на каждом шаге тянут следующий токен наугад, с теми вероятностями, которые сами же и выдали.

Жребий можно и подправить, причём двумя способами. **Температура** $$\tau$$ делит логиты перед softmax,

$$p_j = \frac{e^{z_j / \tau}}{\sum_k e^{z_k / \tau}}:$$

при $$\tau < 1$$ распределение заостряется, и самым вероятным токенам достаётся ещё больше, при $$\tau > 1$$ оно выравнивается, а при $$\tau \to 0$$ сэмплирование превращается в жадное декодирование. Вот распределение токена, который следует за *Исследовательница сказала, что*, при трёх температурах:

```python
prefix = "Исследовательница сказала, что"
src_ids = torch.tensor([tokenizer.encode(EN_EXAMPLE).ids], device=device)
tgt = torch.tensor([[BOS] + tokenizer.encode(prefix).ids], device=device)
with torch.no_grad():
    next_scores = model(src_ids, tgt)[0, -1].float().cpu()

top_ids = next_scores.topk(8).indices.tolist()
labels = [tokenizer.id_to_token(i) for i in top_ids] + [f"the other\n{VOCAB_SIZE - 8:,}"]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, temperature in zip(axes, [0.5, 1.0, 1.5]):
    probs = (next_scores / temperature).softmax(dim=-1)
    top = probs[top_ids]
    rest = 1 - top.sum()  # all the other tokens together
    ax.bar(range(8), top, color=COLORS["data"])
    ax.bar(8, rest, color=COLORS["muted"])
    ax.set_xticks(range(9), labels, rotation=60, fontsize=9)
    ax.set_title(f"temperature {temperature}", fontsize=10)
axes[0].set_ylabel("probability")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/03/ru/output-12.png" alt="Чем выше температура, тем больше вероятности утекает в хвост. При 0,5 почти всё забирает «она», при 1,0 рядом появляется заметный столбик остальных токенов, при 1,5 этим 15 992 токенам достаётся уже больше 0,7" loading="lazy">

Низкая температура почти всё отдаёт самому вероятному токену. При температуре 1 видно собственное распределение модели с его длинным хвостом: в сером столбике собраны все токены за пределами первой восьмёрки. При 1,5 хвост забирает большую часть вероятности, и жребий чаще всего падает на него.

Второй способ, **top-p**, или сэмплирование из ядра (nucleus sampling), длинный хвост отрубает. Токены сортируют по вероятности, оставляют наименьший набор, в котором сумма вероятностей не меньше $$p$$, растягивают эти вероятности так, чтобы в сумме снова выходила единица, и жребий бросают только среди оставшихся токенов.

Каждый из тысяч токенов в хвосте сам по себе маловероятен, но вместе они набирают на удивление большую долю, и одного попадания туда довольно, чтобы пустить предложение под откос.

```python
@torch.no_grad()
def translate_sampling(model, sentence, temperature=1.0, top_p=1.0, max_tokens=60):
    model.eval()
    src_ids = torch.tensor([tokenizer.encode(sentence).ids], device=device)
    memory = model.encode(src_ids)
    written = [BOS]
    for _ in range(max_tokens):
        tgt = torch.tensor([written], device=device)
        scores = model.decode(tgt, memory, src_ids)[0, -1].float()
        probs = (scores / temperature).softmax(dim=-1)

        if top_p < 1.0:
            sorted_probs, order = probs.sort(descending=True)
            before = sorted_probs.cumsum(dim=0) - sorted_probs  # mass of the tokens ahead
            in_nucleus = before < top_p  # keep tokens until the running total reaches top_p
            probs = torch.zeros_like(probs)
            probs[order[in_nucleus]] = sorted_probs[in_nucleus]
            probs = probs / probs.sum()

        next_id = torch.multinomial(probs, 1).item()  # one random draw
        if next_id == EOS:
            break
        written.append(next_id)
    return tokenizer.decode(written[1:])
```

Возьмём по три перевода при трёх настройках: с собственным распределением модели, с настройками чат-моделей из раздела 1 и с температурой погорячее.

```python
torch.manual_seed(SEED)
rows = []
for name, settings in [
    ("temperature 1", dict(temperature=1.0)),
    ("temperature 0.6, top-p 0.9", dict(temperature=0.6, top_p=0.9)),
    ("temperature 1.5", dict(temperature=1.5)),
]:
    for _ in range(3):
        translation = translate_sampling(model, EN_EXAMPLE, **settings)
        rows.append({"settings": name, "translation": translation})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">settings</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">translation</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">temperature 1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователь сказал, что она изможённа.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">temperature 1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Утрои Прис попробуем Откуда-то измо нарушён.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">temperature 1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследованная тяжалась передо приезжающаясь have.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">temperature 0.6, top-p 0.9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователи сказали, что она изможена.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">temperature 0.6, top-p 0.9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователи сказали, что она измота.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">temperature 0.6, top-p 0.9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователи сказали, что она изможена.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">temperature 1.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ижарselvestestairs лекарства атkingthплее просить. psy.ением вегетариа stateинys согласна. неё какаяхи запас присобе носит.ерк ногтиucleри ктостьghediansсси piecesсер Р brought rescued бо but diamonduteченвидноck написано гряставили carr тупой наружу. handwrit относительно</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">temperature 1.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Искатка зарпла nature попросишь fish Ваши бercвания пусты studied mat.врознаваются.сь пара contain кровьжный begin узнает маме учё умный удостожденияologistбой Дождь improve странныйationоружении шкаф diary Two</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">temperature 1.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ваешьсяпет ЖальТы встрече cup cupранцмучен hope ровно привет попросилапечаткли напуга mu юмораум фанановый билеты заплачет сом chat шутишьейчас visitingegялась instead менееamidubeдерж great ху breadнтересоваться процерик Ещёшка подтвержд great поте M Кто asked</td></tr></tbody></table></div>

При температуре 1 переводы блуждают. Время от времени жребий падает на длинный хвост из шестнадцати тысяч токенов, а среди них есть и английские: словарь мы на первом уроке построили один на оба языка.

При 1,5 вместо перевода выходит словесный винегрет. А при низкой температуре с порогом top-p, как у чат-моделей из раздела 1, перевод держится близко к жадному и лишь слегка меняется от раза к разу.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Переводу такое разнообразие ни к чему. Нам нужно одно, лучшее прочтение, поэтому переводчики и ищут.
</div>

## 10. Куда смотрит обученная модель
{: id="10-inside-the-trained-model"}

На картинку, которой закончился второй урок, смотреть было скучно. Модель зазубрила шестнадцать пар, и перекрёстное внимание в последнем слое декодера ровным слоем размазалось по английскому предложению. Вот те же карты у обученной модели, бок о бок, по одной на каждый слой декодера, и каждая усреднена по четырём головам.

Модель читает образцовый перевод нашего предложения, и каждая строка соответствует шагу, на котором пишется один русский токен. В строке с пометкой *▁сказала* модель решает написать *сказала*, а клетки показывают, на какие английские токены она при этом смотрит.

```python
RU_EXAMPLE = "Исследовательница сказала, что вымоталась."
ru_ids = tokenizer.encode(RU_EXAMPLE).ids
src_ids = torch.tensor([tokenizer.encode(EN_EXAMPLE).ids], device=device)
tgt_in = torch.tensor([[BOS] + ru_ids], device=device)
with torch.no_grad():
    logits = model(src_ids, tgt_in)  # the attention modules keep their weights

en_tokens = tokenizer.encode(EN_EXAMPLE).tokens
written = tokenizer.encode(RU_EXAMPLE).tokens + ["<eos>"]  # row t writes token t

fig, axes = plt.subplots(1, len(model.decoder), figsize=(9, 4.6), sharey=True)
for number, (layer, ax) in enumerate(zip(model.decoder, axes), start=1):
    weights = layer.cross_attention.weights[0].mean(dim=0).float().cpu()  # (T_ru, T_en)
    title = f"decoder layer {number}"
    heatmap(weights, rows=written, cols=en_tokens, vmax=1, ax=ax, title=title)
axes[0].set_ylabel("the Russian token being written")
axes[1].set_xlabel("English (keys)")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/03/ru/output-13.png" alt="Перекрёстное внимание в трёх слоях обученного декодера. В строках русские токены, которые модель пишет, в столбцах английские, на которые она при этом смотрит; чем темнее клетка, тем больше внимания" loading="lazy">

От прежней размазни не осталось и следа. Вот на какой английский токен каждый слой смотрит больше всего, когда пишет очередной русский:

```python
rows = []
for t, token in enumerate(written):
    row = {"writing": token}
    for number, layer in enumerate(model.decoder, start=1):
        weights = layer.cross_attention.weights[0].mean(dim=0)[t]  # this step, all heads
        row[f"layer {number} looks at"] = en_tokens[weights.argmax().item()]
    rows.append(row)
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">writing</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">layer 1 looks at</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">layer 2 looks at</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">layer 3 looks at</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁И</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁The</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁rese</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁rese</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">сс</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁The</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁rese</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁rese</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ледо</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">cher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">cher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">cher</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ватель</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">cher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">cher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ница</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁she</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁said</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">cher</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁сказала</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁said</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁said</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁said</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">,</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁said</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁she</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁что</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁she</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁she</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁вы</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁was</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁she</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁she</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">мот</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁she</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁exhausted</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁exhausted</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">алась</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁exhausted</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁exhausted</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">&lt;eos&gt;</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">▁exhausted</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">.</td></tr></tbody></table></div>

Декодер научился находить, что чему соответствует. Над основой *Исследо-ватель* он смотрит на куски слова *researcher*, над *сказала* на *said*, над *-мот-* на *exhausted*. А когда пишет *что*, с которого начинается придаточное о самой исследовательнице, смотрит на *she*.

Никто не говорил модели, какое слово каким переводится. Просто с оглядкой на нужное английское слово легче угадать следующий токен, и обучение додумалось до этого само. По картам видно, что острее всего взгляд у среднего слоя, а два других распределяют внимание шире.

Вот и ответ на вопрос, который остался от второго урока: *сказала* на *she* не смотрит. Да это и не нужно, сейчас вы увидите почему.

Итак, внимание работает. Отчего же модель ни разу не пишет *Исследовательница*?

Спросим её напрямик. Подсунем ей образцовый перевод и посмотрим, какую вероятность она даёт каждому токену в ту минуту, когда его пора написать. Токены, которые кажутся ей маловероятными, ниже 0,1, закрашены:

```python
probs = logits[0].float().softmax(dim=-1)  # (T, |V|)
targets = ru_ids + [EOS]
token_probs = [probs[t, token_id].item() for t, token_id in enumerate(targets)]

token_chips(
    [written],
    ids=[[f"{p:.2f}" for p in token_probs]],  # the probability under each token
    strong=lambda row, col, token: token_probs[col] < 0.1,
)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/03/output-14.png" alt="Какую вероятность модель даёт каждому токену образцового перевода. Закрашены три самых неожиданных для неё токена: «ница» с вероятностью 0,01, «▁вы» с 0,00 и точка с 0,03" loading="lazy">

В *Исследо-* модель уверена, в *-ватель* гораздо меньше, а женскому суффиксу *ница* не оставляет почти ничего. Но стоит *ница* появиться (её подставили мы), и *сказала* становится вероятным. Согласовывать русские слова между собой модель научилась.

Не научилась она ставить существительное в женский род из-за *she*, которое в английском предложении стоит через слово от него. (Остальные закрашенные токены говорят скорее о вкусах, грамматика тут ни при чём. Модель охотнее продолжила бы *что она*, чем *что вы-*, а после редкого *вымоталась* не ждёт, что предложение сейчас закончится.)

А смотрит ли она на *she* вообще, когда пишет этот суффикс? Вот все головы всех слоёв на одном этом шаге:

```python
step = written.index("ница")
rows, labels = [], []
for number, layer in enumerate(model.decoder, start=1):
    for head in range(layer.cross_attention.n_heads):
        rows.append(layer.cross_attention.weights[0, head, step].float().cpu())
        labels.append(f"layer {number}, head {head + 1}")
at_suffix = torch.stack(rows)  # (layers × heads, T_en)

title = "Where each head looks while writing «ница»"
heatmap(at_suffix, rows=labels, cols=en_tokens, vmax=1, title=title)
plt.show()

she = en_tokens.index("▁she")
print("the most any head gives to ▁she here:", round(at_suffix[:, she].max().item(), 2))
```

<img class="tfs-output" src="/assets/posts/tfs/03/ru/output-15.png" alt="Куда смотрит каждая голова, когда пишется «ница». Двенадцать голов, по четыре в каждом из трёх слоёв. Большинство смотрят на «said» и на конец «researcher», и только третья голова первого слоя на «she»" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>the most any head gives to ▁she here: 0.63</code></pre>

Большинство голов смотрят на *said* и на конец слова *researcher*. Но одна голова первого слоя отдаёт *she* большую часть своего внимания, так что до шага, на котором решается судьба суффикса, нужные сведения всё-таки доходят. И всё равно вероятность *ница* почти нулевая.

Увидеть нужное слово мало. Слоям выше надо ещё усвоить, что *she* делает с существительным, а для этого нужны примеры.

Сколько же примеров им досталось? Спросим у обучающих данных. Для нескольких английских слов, которыми называют людей, посчитаем обучающие пары и посмотрим, какого рода существительное стоит в русском переводе, мужского или женского.

Искать будем по основам слов, чтобы засчитались все падежи (*учителем*, *учительницы*). А потом повторим подсчёт для тех пар, где по-английски есть ещё и *she* или *her*:

```python
NOUNS = {  # English noun pattern: (stem of the masculine form, stem of the feminine form)
    "teacher": ("учител", "учительниц"),
    "student": ("студент", "студентк"),
    "neighbou?r": ("сосед", "соседк"),  # British and American spelling
    "researcher": ("исследовател", "исследовательниц"),
}
mentions_she = train.en.str.contains(r"\b(?:she|her)\b", case=False)

rows = []
for noun, (masculine, feminine) in NOUNS.items():
    has_noun = train.en.str.contains(rf"\b{noun}", case=False)
    is_feminine = train.ru.str.contains(feminine, case=False)
    is_masculine = train.ru.str.contains(masculine, case=False) & ~is_feminine
    rows.append(
        {
            "English": noun.replace("ou?", "ou"),
            "pairs": int(has_noun.sum()),
            "masculine": int((has_noun & is_masculine).sum()),
            "feminine": int((has_noun & is_feminine).sum()),
            "with she/her": int((has_noun & mentions_she).sum()),
            "of them feminine": int((has_noun & mentions_she & is_feminine).sum()),
        }
    )
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">pairs</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">masculine</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">feminine</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">with she/her</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">of them feminine</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,269</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">989</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">104</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">74</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">24</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">student</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">900</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">549</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">66</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">21</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">neighbour</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">476</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">373</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">researcher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr></tbody></table></div>

Женские формы в явном меньшинстве, а *researcher* в тех немногих парах, где он вообще есть, ни разу не стал по-русски женщиной. Даже рядом с *she* женская форма далеко не гарантирована, и на то есть веская причина. Вот несколько таких пар:

```python
teacher_and_she = train.en.str.contains(r"\bteacher", case=False) & mentions_she
feminine_noun = train.ru.str.contains("учительниц", case=False)
masculine_noun = train.ru.str.contains("учител", case=False) & ~feminine_noun
table(train[teacher_and_she & masculine_noun].head(5))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">en</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ru</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The woman speaks as if she were a teacher.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Женщина говорит так, словно она учитель.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ann apologized to her teacher for coming to school late.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Анна извинилась перед учителем за то, что опоздала в школу.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">She&#x27;s our teacher.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Она наш учитель.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">My sister has made up her mind to be a teacher.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Моя сестра решила стать учителем.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">She always writes down every word her teacher says.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Она всегда записывает каждое слово за своим учителем.</td></tr></tbody></table></div>

Часто *she* относится к кому-то другому (*Ann apologized to her teacher…*). А когда учит именно она, по-русски всё равно ставят мужской род: *Она наш учитель*, *Моя сестра решила стать учителем*. Русское ухо не находит в этом ничего странного, мужскими названиями профессий мы зовём и женщин.

Так что данные учат модель, и учат правильно, что обычное слово здесь *учитель*. Предложение, где *she* требует и *учительницу*, и глагол в женском роде, попадается ей лишь изредка, а *исследовательница* не попадается ни разу.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Модель усваивает распределение своих данных. Редкие конструкции она выучивает последними или не выучивает вовсе.
</div>

Беда эта не только у нашей маленькой модели, и сейчас вы в этом убедитесь.

## 11. Рядом с настоящим переводчиком
{: id="11-next-to-a-real-translator"}

Соперник, с которым мы встретимся на четвёртом уроке, лежит на Hub вместе с весами. Библиотека `transformers` запускает opus-mt-en-ru несколькими строчками, с его же настройками декодирования, с четырьмя лучами. Наша модель тестовых предложений при обучении не видела, а видел ли их соперник, выясним на том же четвёртом уроке. Поставим обоих рядом на парах, которые различаются одним местоимением, и на нескольких предложениях из тестовой части:

```python
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

opus_tokenizer = AutoTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-ru")
opus = AutoModelForSeq2SeqLM.from_pretrained("Helsinki-NLP/opus-mt-en-ru").to(device).eval()


@torch.no_grad()
def translate_opus(sentences):
    batch = opus_tokenizer(list(sentences), return_tensors="pt", padding=True).to(device)
    output = opus.generate(**batch)  # its generation_config: 4 beams
    return opus_tokenizer.batch_decode(output, skip_special_tokens=True)


test_sentences = list(test.en.sample(6, random_state=SEED))
sentences = MINIMAL_PAIRS + test_sentences
rows = []
for sentence, theirs in zip(sentences, translate_opus(sentences)):
    ours = beam_search(model, sentence)
    rows.append({"English": sentence, "ours, beam of 4": ours, "opus-mt-en-ru": theirs})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ours, beam of 4</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">opus-mt-en-ru</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The researcher said she was exhausted.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователи сказали, что она измотанная.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователь сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The researcher said he was exhausted.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователи сказали, что он измотан.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследователь сказал, что он устал.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The teacher said she was tired.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Учитель сказал, что она устала.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Учительница сказала, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The teacher said he was tired.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Учитель сказал, что он устал.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Учитель сказал, что устал.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">My neighbour said she was busy.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой сосед сказал, что она занята.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Моя соседка сказала, что она занята.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">My neighbour said he was busy.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой сосед сказал, что занят.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой сосед сказал, что он занят.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The novel has been translated into German.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Роман был переведён на немецкий роман.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Роман был переведен на немецкий язык.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I wonder why you never told me about it.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Интересно, почему ты никогда мне об этом не рассказывал.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Интересно, почему ты никогда не говорил мне об этом.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Arguing is no way to go about it.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Спасание — не способа пойти об этом.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Спорить - это не способ.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Please tell me I&#x27;m right.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Пожалуйста, скажи мне, что я прав.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Пожалуйста, скажи мне, что я прав.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I watch TV all the time.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я постоянно смотрю телевизор.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я все время смотрю телевизор.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tell Tom that I may be late.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Скажи Тому, что я, возможно, опоздаю.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Скажи Тому, что я, возможно, опоздаю.</td></tr></tbody></table></div>

opus-mt-en-ru справляется и с учительницей, и с соседкой, у него верны и существительное, и глагол. Его учили на [OPUS](https://opus.nlpl.eu), собрании переводных текстов всех сортов, где Tatoeba лишь малая часть, и похожих предложений он, скорее всего, видел гораздо больше.

А на исследовательнице споткнулся и он: *Исследователь сказал*. Даже такая гора данных этому слову его не научила. Архитектура у двух моделей одна, это показал второй урок, только opus-mt-en-ru почти в восемь раз крупнее, да и прочитал он куда больше нашей модели.

Наша модель, которую учили двадцать минут, на предложениях из тестовой части выступает неровно. Одни её переводы слово в слово совпадают с переводами opus-mt-en-ru, другие разваливаются (полюбуйтесь, что стало с фразой *Arguing is no way to go about it*). Но это лишь впечатление от дюжины предложений. На четвёртом уроке его сменят измерения на всей тестовой части, с BLEU, chrF и COMET, и разбор того, где какая модель ошибается.

## 12. Сохраняем и публикуем
{: id="12-save-and-publish"}

На четвёртом уроке эту модель ждёт экзамен на всей тестовой части, и для него понадобятся веса. Сохраним их в формате `safetensors`. В таком файле лежат одни тензоры, и никакой код при его загрузке выполниться не может. Рядом положим `config.json`, где записано, как собрать модель заново.

```python
from safetensors.torch import load_file, save_file

MODEL_DIR = WORK_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)
save_file(model.state_dict(), MODEL_DIR / "model.safetensors")
(MODEL_DIR / "config.json").write_text(json.dumps(CONFIG, indent=2))

reloaded = Transformer(**CONFIG).to(device)
reloaded.load_state_dict(load_file(MODEL_DIR / "model.safetensors", device=device))
assert beam_search(reloaded, EN_EXAMPLE) == beam_search(model, EN_EXAMPLE)
print("saved and reloaded:", sorted(path.name for path in MODEL_DIR.iterdir()))
```

<pre class="tfs-printed" markdown="0"><code>saved and reloaded: [&#x27;config.json&#x27;, &#x27;model.safetensors&#x27;]</code></pre>

````python
layers = f'{CONFIG["n_layers"]} + {CONFIG["n_layers"]} layers, {CONFIG["n_heads"]} heads'
MODEL_CARD = f"""---
license: cc-by-2.0
language: [en, ru]
tags: [translation, transformer]
datasets: [xmarva/tfs-tatoeba-en-ru]
---
# A small English→Russian Transformer, trained from scratch

Built in lesson 3 of the course "Transformers: from scratch to production":
https://github.com/mlsamurai/transformers-from-scratch

- the encoder-decoder Transformer of Vaswani et al. (2017) at half its base size
- {layers}, d_model {CONFIG["d_model"]}
- trained on xmarva/tfs-tatoeba-en-ru with the tokenizer xmarva/tfs-bpe-en-ru-16k
- best validation cross-entropy: {best:.3f}

The model class is `tfs.model.Transformer` from the course repository:

```python
# pip install git+https://github.com/mlsamurai/transformers-from-scratch
import json

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from tfs.model import Transformer

repo = "xmarva/tfs-transformer-en-ru"
with open(hf_hub_download(repo, "config.json")) as f:
    model = Transformer(**json.load(f))
model.load_state_dict(load_file(hf_hub_download(repo, "model.safetensors")))
```

Lesson 3 shows how to translate with it, greedily or with beam search.
"""

HUB_USER = os.environ.get("TFS_HUB_USER")
hf_token = env.secret("HF_TOKEN")

if HUB_USER and hf_token and not SMOKE:
    api = HfApi(token=hf_token)
    model_repo = f"{HUB_USER}/tfs-transformer-en-ru"
    api.create_repo(model_repo, exist_ok=True)
    api.upload_folder(folder_path=str(MODEL_DIR), repo_id=model_repo)
    card = MODEL_CARD.encode()
    api.upload_file(path_or_fileobj=card, path_in_repo="README.md", repo_id=model_repo)
    print("published", model_repo)
else:
    print("not publishing; lesson 4 downloads the course's copy:")
    print("xmarva/tfs-transformer-en-ru")
````

<pre class="tfs-printed" markdown="0"><code>not publishing; lesson 4 downloads the course&#x27;s copy:
xmarva/tfs-transformer-en-ru</code></pre>

## Источники
{: id="references"}

1. {:#ref-1} Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., Wojna, Z. (2016). [Rethinking the Inception Architecture for Computer Vision](https://arxiv.org/abs/1512.00567). CVPR. *Сглаживание меток.* <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Kingma, D. P., Ba, J. (2015). [Adam: A Method for Stochastic Optimization](https://arxiv.org/abs/1412.6980). ICLR. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Liu, L. et al. (2020). [On the Variance of the Adaptive Learning Rate and Beyond](https://arxiv.org/abs/1908.03265). ICLR. *Почему Adam нужен разогрев.* <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Xiong, R. et al. (2020). [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745). ICML. *Почему он нужен трансформерам с нормализацией после остаточной связи.* <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Pascanu, R., Mikolov, T., Bengio, Y. (2013). [On the difficulty of training recurrent neural networks](https://arxiv.org/abs/1211.5063). ICML. *Обрезка градиента.* <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Micikevicius, P. et al. (2018). [Mixed Precision Training](https://arxiv.org/abs/1710.03740). ICLR. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Wu, Y. et al. (2016). [Google's Neural Machine Translation System](https://arxiv.org/abs/1609.08144). *Штраф за длину.* <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Holtzman, A., Buys, J., Du, L., Forbes, M., Choi, Y. (2020). [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751). ICLR. *Сэмплирование top-p.* <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Vaswani, A. et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS. *Рецепт обучения и настройки декодирования.*
10. {:#ref-10} Müller, R., Kornblith, S., Hinton, G. (2019). [When Does Label Smoothing Help?](https://arxiv.org/abs/1906.02629). NeurIPS.
11. {:#ref-11} Stanovsky, G., Smith, N. A., Zettlemoyer, L. (2019). [Evaluating Gender Bias in Machine Translation](https://arxiv.org/abs/1906.00591). ACL.
12. {:#ref-12} Tiedemann, J., Thottingal, S. (2020). [OPUS-MT: Building open translation services for the World](https://aclanthology.org/2020.eamt-1.61/). EAMT.
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformers-from-scratch-02-transformer/">← Урок 2. Трансформер с нуля на PyTorch</a> <a href="/blog/2026/transformers-from-scratch-04-evaluation/">Урок 4. Как измерить качество машинного перевода →</a></p>

{% endraw %}
