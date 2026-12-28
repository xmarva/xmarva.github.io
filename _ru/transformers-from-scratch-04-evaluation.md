---
layout: post
lang: ru
permalink: /ru/blog/2026/transformers-from-scratch-04-evaluation/
title: "Как измерить качество машинного перевода"
date: 2025-08-11 13:00:00
last_updated: 2026-11-02
description: "Пишем с нуля BLEU, chrF и COMET, сверяем сами метрики с оценками профессиональных переводчиков и выясняем, не подсматривал ли соперник в тест"
tags: [transformers-from-scratch, machine-translation, evaluation, bleu, comet]
categories: machine-learning
thumbnail: /assets/posts/tfs/04/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/tfs/04/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Трансформеры с нуля до продакшена</strong> · урок 4 из 10 · <a href="/teaching/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformers-from-scratch-04-bleu-chrf-comet">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformers-from-scratch/blob/main/notebooks/colab/04_evaluation.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformers-from-scratch">код на GitHub</a></p>

Измерить качество перевода берутся и люди, и программы, вот только победители у них бывают разные. На WMT24, главном соревновании машинных переводчиков, люди прочли переводы и в 9 языковых парах из 11 присудили победу модели Claude 3.5 Sonnet.

Автоматический рейтинг во всех парах ставил на первое место другую систему, Tower 70B от Unbabel, и организаторы назвали вероятную причину. Лучший из своих вариантов перевода Tower выбирала с помощью COMET, той самой метрики, на которую опирался и рейтинг. Система научилась угождать судье.

А ведь почти всю свою историю машинный перевод мерили прибором куда более грубым. Из 769 статей о машинном переводе, вышедших с 2010 по 2020 год, метрику BLEU приводили 98,8 %, а 74,3 % не приводили ничего другого <sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Marie, B., Fujita, A., Rubino, R. (2021). Scientific Credibility of Machine Translation Research: A Meta-Evaluation of 769 Papers. ACL.">1</a>]</sup>.

В 2022 году организаторы соревнования метрик на той же WMT вынесли прямо в название отчёта призыв *Stop Using BLEU*, «перестаньте пользоваться BLEU». Чем она им не угодила, видно по одному предложению из нашей собственной тестовой части:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/04/ru/hero-light.png" width="760" alt="Один верный перевод против пятнадцати верных образцов. opus-mt-en-ru переводит «Are you coming alone?» как «Ты идёшь одна?», а в тестовой части у этого предложения 15 русских переводов, и каждый составляет отдельную пару. Если сверять с ними по очереди, один и тот же верный перевод получает BLEU от 16 до 35" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/04/ru/hero-dark.png" width="760" alt="Один верный перевод против пятнадцати верных образцов. opus-mt-en-ru переводит «Are you coming alone?» как «Ты идёшь одна?», а в тестовой части у этого предложения 15 русских переводов, и каждый составляет отдельную пару. Если сверять с ними по очереди, один и тот же верный перевод получает BLEU от 16 до 35" loading="lazy">

Перевод верный. Верны и все пятнадцать **образцов** (references), то есть человеческих переводов, с которыми сверяют машинный. По-русски приходится решать то, о чём английский умалчивает: на «ты» или на «вы», мужчина или женщина, пешком или на колёсах. Добровольцы, которые пополняют Tatoeba, записали почти все сочетания.

В нашей тестовой части каждый из них лежит отдельной парой. Поэтому один и тот же перевод получает пятнадцать отметок, и все пятнадцать раз BLEU находит его посредственным.

На этом уроке вы с нуля напишете BLEU, chrF и COMET, сверите каждую метрику с её общепринятой реализацией, а потом проверите и сами метрики. После этого они ответят на вопросы, которые остались от третьего урока: лучше ли переводит лучевой поиск, чем жадное декодирование, и далеко ли нашей модели, обученной за двадцать минут, до opus-mt-en-ru.

По дороге обнаружится, что соперник заранее видел четверть экзамена, и мы выясним, помогло ли ему это.

**Что мы сделаем**

1. Воспроизведём опубликованную оценку opus-mt-en-ru и поймём, почему опубликованные оценки так часто нельзя сравнивать между собой.
2. Напишем BLEU и chrF и увидим, что вытворяют с ними токенизация, буква ё и несколько образцов у одного предложения.
3. Разберём по винтику COMET: напишем её прямой проход по чекпойнту и сверим с официальным пакетом.
4. Проверим метрики на оценках профессиональных переводчиков и на переводах, испорченных нарочно.
5. Сравним нашу модель с opus-mt-en-ru, на этот раз с доверительными интервалами, найдём тестовые пары, которые opus-mt видел при обучении, и посмотрим, где какая модель ошибается.

**Что понадобится**: видеокарта. В Kaggle её включают в меню *Settings → Accelerator → GPU*, а в Colab в меню *Runtime → Change runtime type → T4 GPU*.

Данные и токенизатор первого урока, модель третьего, opus-mt-en-ru и чекпойнт COMET (2,3 ГБ) ноутбук скачает сам. На T4 он выполняется минут за двадцать.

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

Тестовую часть, которую мы собрали на первом уроке, берём с Hugging Face Hub:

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

## 1. Чего стоит число из карточки
{: id="1-a-score-from-a-model-card"}

Карточка переводчика opus-mt-en-ru, рядом с которым мы поставили нашу модель на третьем уроке, заканчивается на Hub таблицей оценок. Прочитаем её прямо оттуда:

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

Две метрики, восемь тестов. Последняя строка ближе всего к нашим данным, но и она посчитана на другом тесте.

Карточку написали в феврале 2020 года, ещё до того, как Tatoeba Translation Challenge <sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Tiedemann, J. (2020). The Tatoeba Translation Challenge – Realistic Data Sets for Low Resource and Multilingual MT. WMT.">2</a>]</sup> опубликовал тест, которым пользуемся мы. За словом *Tatoeba* в ней стоит выборка из 5000 пар, которую по рецепту обучения отложили из корпуса Tatoeba.

Команда OPUS-MT ведёт таблицу лидеров, где старые модели заново оценивают на новых тестах. Вот как opus-mt-en-ru справился с тремя выпусками англо-русского теста из Tatoeba Challenge:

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

Модель та же, веса те же, а числа три, и над каждым написано Tatoeba. С каждым выпуском тест рос, и наш, v2023-09-26, самый новый. Выпуск v2021-08-07 вошёл в него целиком, и верить мне на слово не нужно: скачаем его, нормализуем так же, как нормализовали свой на первом уроке, и поищем каждую пару в нашей тестовой части.

Нормализация осталась такой же, как на первом уроке: форма Unicode NFKC, никаких знаков ударения, прямые кавычки, одно тире на все случаи и один пробел между словами.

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

Все пары до единой на месте. Значит, число из таблицы лидеров мы можем получить сами, а с этого и надо начинать знакомство с любой метрикой, прежде чем ей доверять. Переведём эти предложения моделью opus-mt-en-ru в том виде, в каком она опубликована на Hub, и оценим их с помощью sacreBLEU, общепринятой реализации BLEU и chrF.

Настройки декодирования оставим переводчику родные, те самые четыре луча, которые мы видели на третьем уроке. Сортировка собирает в один батч похожие по длине предложения, а кэш следит, чтобы ни одно не переводилось дважды: одно английское предложение может встретиться в нескольких тестовых парах.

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

BLEU совпала с таблицей лидеров до десятых, chrF разошлась с ней на волосок. Чуда тут нет: тест тот же, веса те же, метрика та же, и те же у неё настройки (их записывает последняя строка, signature).

Измените любое из этих четырёх условий, и числа разойдутся. Оценка 48,4 в карточке и оценки в таблице лидеров относятся к одним и тем же весам, но к разным тестам, и ничто в карточке не предупредит вас, что под именем Tatoeba в ней скрывается совсем не тот тест, которым пользуются все остальные.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Оценку можно сравнивать только с оценками на том же тесте, по тем же образцам и с теми же настройками метрики.
</div>

## 2. План матча
{: id="2-the-plan"}

Разминка окончена, впереди главное: наша модель против opus-mt-en-ru на всей нашей тестовой части.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/04/ru/plan-light.png" width="760" alt="План урока. Тестовые пары переводят три системы: наша модель с жадным декодированием, она же с лучевым поиском и opus-mt-en-ru. Переводы сверяют с образцами метрики BLEU, chrF и COMET, сами метрики проверяют по оценкам профессиональных переводчиков и на переводах, испорченных нарочно, а разницу между системами снабжают доверительными интервалами с помощью бутстрэпа" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/04/ru/plan-dark.png" width="760" alt="План урока. Тестовые пары переводят три системы: наша модель с жадным декодированием, она же с лучевым поиском и opus-mt-en-ru. Переводы сверяют с образцами метрики BLEU, chrF и COMET, сами метрики проверяют по оценкам профессиональных переводчиков и на переводах, испорченных нарочно, а разницу между системами снабжают доверительными интервалами с помощью бутстрэпа" loading="lazy">

Три переводчика, три метрики. BLEU считает общие слова, chrF — общие символы, а COMET и сама нейросеть, которую учили предсказывать, какую оценку поставил бы человек. Во второй половине урока судить будем уже самих судей.

## 3. Переводим тестовую часть
{: id="3-translating-the-test-set"}

Модель и токенизатор берём с Hub, где они лежат после третьего и первого уроков:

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

Лучевой поиск, написанный на третьем уроке, переводил по одному предложению, и на всю тестовую часть у него ушёл бы почти час.

В пакете курса, в `tfs.decoding`, лежат те же две процедуры, жадная и лучевая, повторённые в точности, с одним отличием: на каждом шаге незаконченные лучи многих предложений проходят через декодер вместе. Соседство в батче не должно изменить ни одного перевода. Проверим это на предложениях третьего урока, переведя сперва каждое отдельно, а потом все сразу:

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

Остаётся трижды перевести все английские предложения тестовой части, без повторов. Каждый переводчик видит предложение один раз, сколько бы образцов к нему ни прилагалось.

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

Прежде чем ставить оценки, уравняем условия. На первом уроке мы нормализовали наши образцы, поэтому вместо «ёлочек» в них прямые кавычки, а тире только одного вида.

Наша модель училась на нормализованном тексте и пишет так же. opus-mt-en-ru учился на сыром и ставит «ёлочки», которых в наших образцах нет, и метрика засчитала бы их как неверные символы. Чтобы сравнение было честным, проведём все переводы через ту же нормализацию, через которую прошли образцы:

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

## 4. BLEU считает слова
{: id="4-bleu"}

**BLEU**<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Papineni, K., Roukos, S., Ward, T., Zhu, W.-J. (2002). BLEU: a Method for Automatic Evaluation of Machine Translation. ACL.">3</a>]</sup> спрашивает без обиняков: сколько цепочек слов из перевода есть и в образце? Считает она **n-граммы**, то есть n слов подряд, при n от 1 до 4. Если совпали отдельные слова, переводчик выбрал нужные слова, а если совпали и четвёрки, то ещё и поставил их в нужном порядке.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/04/ru/bleu-ngrams-light.png" width="760" alt="Один синоним ломает n-граммы любой длины. Наша модель переводит «Tell Tom that I may be late.» как «Скажи Тому, что я, возможно, опоздаю.», а в образце вместо «возможно» стоит «может быть». Отдельных слов совпало 9 из 10, а четвёрок только 3 из 7, и вместе со штрафом за краткость верный перевод получает BLEU 60" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/04/ru/bleu-ngrams-dark.png" width="760" alt="Один синоним ломает n-граммы любой длины. Наша модель переводит «Tell Tom that I may be late.» как «Скажи Тому, что я, возможно, опоздаю.», а в образце вместо «возможно» стоит «может быть». Отдельных слов совпало 9 из 10, а четвёрок только 3 из 7, и вместе со штрафом за краткость верный перевод получает BLEU 60" loading="lazy">

Две тонкости не дают метрику обмануть. Слово, которое перевод повторяет, засчитывается самое большее столько раз, сколько оно встречается в образце. Это называется **отсечением** (clipping), и потому десять раз подряд напечатать «Том» бесполезно.

Но и точность (precision), то есть доля n-грамм перевода, которые нашлись в образце, сама по себе наградила бы трусливого переводчика, который говорит только то, в чём уверен. В переводе «Том.» каждое слово есть в образце. Поэтому, если переводы короче образцов, BLEU умножает оценку ещё и на **штраф за краткость** (brevity penalty).

$$p_n = \frac{\sum_{s} \sum_{g \in G_n(h_s)} \min\big(c_{h_s}(g),\, c_{r_s}(g)\big)}{\sum_{s} \sum_{g \in
G_n(h_s)} c_{h_s}(g)}, \qquad \mathrm{BP} = \begin{cases} 1 & c > r \\ e^{\,1 - r/c} & c \le r \end{cases},
\qquad \mathrm{BLEU} = \mathrm{BP} \cdot \exp\Big(\frac{1}{4} \sum_{n=1}^{4} \log p_n\Big).$$

Здесь $$G_n(h_s)$$ — набор разных n-грамм в переводе $$h_s$$ тестового предложения $$s$$, $$c_{h_s}(g)$$ — сколько раз n-грамма $$g$$ встретилась в переводе, $$c_{r_s}(g)$$ — сколько раз она есть в образце, а минимум из двух чисел и есть отсечение. Наконец, $$p_n$$ — доля n-грамм перевода, которые подтверждает образец, причём обе суммы сначала берут по всему тесту и только потом делят одну на другую.

$$c$$ и $$r$$ — общая длина всех переводов и всех образцов, в словах. Четыре точности сводит вместе среднее геометрическое, а оно ничего не прощает: ноль при любом $$n$$ обнуляет всю оценку. В статьях пишут это число, умноженное на 100.

Заметьте, что BLEU описывает весь тест целиком. Её создатели, Папинени с соавторами, сами об этом предупреждали: метрике «достаточно совпадать с суждением людей в среднем по тестовому корпусу, а оценки отдельных предложений часто будут с ним расходиться». Картинка выше с её единственным предложением помогает понять метрику, но судить по ней о переводе нельзя.

Прежде чем считать слова, надо договориться, что такое слово. Где в «забыл,» кончается глагол и начинается запятая? Токенизатор, который sacreBLEU берёт по умолчанию, называется **13a** и отделяет знаки препинания от слов. Возьмём его взаймы, чтобы наша BLEU и BLEU из sacreBLEU видели одни и те же слова и сверить их можно было до последнего знака:

```python
from sacrebleu.tokenizers.tokenizer_13a import Tokenizer13a

tokenize_13a = Tokenizer13a()
print(tokenize_13a("Том забыл, чтобы я забыл дверь.").split())
```

<pre class="tfs-printed" markdown="0"><code>[&#x27;Том&#x27;, &#x27;забыл&#x27;, &#x27;,&#x27;, &#x27;чтобы&#x27;, &#x27;я&#x27;, &#x27;забыл&#x27;, &#x27;дверь&#x27;, &#x27;.&#x27;]</code></pre>

Считать будет функция `bleu_stats`. Она возвращает всё, что BLEU нужно от одного предложения: сколько n-грамм совпало и сколько их всего при каждом $$n$$, и ещё две длины. Принимать несколько образцов она умеет сразу, это понадобится в разделе 6. Тогда n-грамма засчитывается самое большее столько раз, сколько она встречается в том образце, где её больше всего, а длиной образца считается та, что ближе всего к длине перевода.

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

Остаётся применить формулу к суммам по всему тесту:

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

Возьмём тест из трёх предложений, такой маленький, что проверить его можно вручную. Первое предложение на третьем уроке написала наша модель после двух эпох обучения, и второе «забыл» в нём отсекается.

Второе отличается от образца одной буквой, третье взято с картинки.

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

Слово «забыл» засчитано один раз. Потерянная ё стоила второму предложению целого слова и всех n-грамм вокруг него, и точно так же синоним обошёлся третьему. Два перевода из трёх верны, а весь тест не набрал и половины от возможных ста.

Очередь за настоящим тестом. Статистику каждого предложения мы посчитаем один раз и сохраним, а раздел 10 будет тысячу раз составлять из неё случайные выборки.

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

На всех системах наши функции совпадают с sacreBLEU до последнего знака.

<p class="takeaway" markdown="1">Впереди opus-mt-en-ru, у него BLEU 45,4. Наша модель с лучевым поиском набрала 40,8, примерно на пункт больше, чем с жадным декодированием, где выходит 39,6.</p>

Много ли это, один пункт, выясним в разделе 10. А сначала посмотрим, от чего меняются эти числа, пока в самих переводах не меняется ни буквы.

Как дорого каждой системе обходится штраф за краткость? Отметим отношение общих длин $$c/r$$ на кривой штрафа:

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

<img class="tfs-output" src="/assets/posts/tfs/04/ru/output-01.png" alt="Штраф за краткость у трёх систем. Если переводы длиннее образцов, штрафа нет, если короче, оценка умножается на число меньше 1. У нашей модели отношение c/r равно 1,004 с жадным декодированием и 0,979 с лучевым поиском, у opus-mt-en-ru 0,992" loading="lazy">

При жадном декодировании слов выходит чуть больше, чем в образцах, и платить не за что. А лучевой поиск пишет коротковато и платит: третий урок предупреждал, что он предпочитает короткие переводы, и штраф за длину исправляет это лишь отчасти. Часть выигрыша в точности, который лучевой поиск принёс нашей модели, штраф за краткость забирает обратно. opus-mt-en-ru тоже ищет четырьмя лучами и тоже платит, но меньше.

### Зачем оценке BLEU подпись
{: id="tokenization-and-why-a-bleu-score-needs-a-signature"}

Токенизатор 13a происходит от `mteval-v13a.pl`, скрипта на Perl, которым на WMT много лет выставляли оценки. Он отделяет от слов знаки препинания из ASCII и больше никакие. В исходном коде sacreBLEU прямо помечено, что написан он «в расчёте на западные языки».

Русские «ёлочки» и многоточие «…» остаются приклеенными к словам. Токенизатор `intl` отделяет все знаки препинания, какие есть в Unicode. Сравним их на одном из сырых переводов opus-mt-en-ru:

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

<img class="tfs-output" src="/assets/posts/tfs/04/output-02.png" alt="Одно предложение и два токенизатора. 13a оставляет кавычки-ёлочки приклеенными к первому и последнему слову прямой речи, а intl отделяет их в самостоятельные токены" loading="lazy">

Слова другие, n-граммы другие, и BLEU выходит другая. Насколько другая, покажет таблица. Системы, переводы и образцы в ней те же, меняются только токенизатор из sacreBLEU и регистр букв, который то сохраняют, то приводят к строчному:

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

Без токенизации (`none`) «забыл,» и «забыл» становятся разными словами, и все оценки падают на несколько пунктов. Если считать словом каждый символ (`char`), оценки раздуваются больше чем на двадцать пунктов.

Приведение к строчным немного прибавляет. Замена `13a` на `intl` на нашем нормализованном тексте прибавляет ещё меньше, потому что на первом уроке мы превратили «ёлочки» в прямые кавычки, а их 13a отделять умеет. Системы ни разу не поменялись местами. Зато сами числа гуляют, и размах у них больше, чем разрыв между лучевым поиском и жадным декодированием.

Потому-то [Мэтт Пост (2018)](https://aclanthology.org/W18-6319/) и написал sacreBLEU, а заодно попросил всех приводить рядом с каждой оценкой её **подпись** (signature). По его измерениям, на одних и тех же переводах общеупотребительные настройки расходятся между собой на величину до 1,8 BLEU, а в англо-русской паре на 1,3. Без подписи оценку не с чем сравнивать:

```python
metric = sacrebleu.BLEU()
metric.corpus_score(list(test["ours, beam"]), [list(test.ru)])  # a signature needs a score
print(metric.get_signature())
```

<pre class="tfs-printed" markdown="0"><code>nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0</code></pre>

`nrefs:1`: на предложение приходится один образец. `case:mixed`: регистр букв важен. `eff:no`: обошлись без уловки под названием effective order, которая выручает предложения короче четырёх слов.

`tok:13a`: какой взят токенизатор. `smooth:exp`: что делать, если совпадений ноль. `version`: версия пакета, потому что реализации тоже меняются.

Но и подпись не спасёт, если различаются сами тексты. Образцы мы нормализовали ещё на первом уроке, поэтому пришлось нормализовать и переводы opus-mt-en-ru. Без этого его оценка падает всего лишь из-за формы кавычек и тире:

```python
raw_by_pair = test.en.map(dict(zip(sentences, opus_raw)))
raw_bleu = sacrebleu.corpus_bleu(list(raw_by_pair), [list(test.ru)]).score
print("opus-mt-en-ru, raw:       ", round(raw_bleu, 2))
print("opus-mt-en-ru, normalized:", round(bleu_from_stats(bleu_rows["opus-mt-en-ru"]), 2))
```

<pre class="tfs-printed" markdown="0"><code>opus-mt-en-ru, raw:        44.47
opus-mt-en-ru, normalized: 45.39</code></pre>

### Во что обходится буква ё
{: id="the-letter-ё"}

В печати вместо ё обычно ставят е: «все» вместо «всё», «еще» вместо «ещё». Оба написания правильны, обязательна ё только там, где без неё слово можно прочесть неверно.

Добровольцы Tatoeba букву ё пишут нередко. Насколько часто, и следуют ли их примеру три наших переводчика?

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

Наша модель училась на Tatoeba и ставит ё примерно так же часто, как образцы. opus-mt-en-ru учился на всём OPUS и по большей части обходится без неё.

Если ё и е уравнять, opus-mt-en-ru прибавляет больше пункта BLEU, а наша модель почти ничего. Выходит, типографика подыгрывала нашей модели, и на самом деле opus-mt-en-ru ушёл вперёд дальше, чем казалось. Одну букву он пишет так, как принято в русской печати, а BLEU объявляет это ошибкой перевода.

## 5. chrF считает символы
{: id="5-chrf"}

Русское слово собрано из частей: за основой идут суффиксы и окончания, а в них падеж, число и род. Как от этого разбухает словарь, мы подсчитали на первом уроке.

BLEU же ставит за верное слово в неверной форме столько же, сколько за пропущенное: «сказал» для неё не «сказала», «Тому» не «Том». Метрике для русского языка не мешало бы засчитывать отчасти верное слово хотя бы отчасти.

**chrF**<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Popović, M. (2015). chrF: character n-gram F-score for automatic MT evaluation. WMT.">4</a>]</sup> так и делает, потому что вместо слов считает символы. Она убирает пробелы, берёт из перевода и образца символьные n-граммы при n от 1 до 6 и смотрит, сколько среди них общих:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/04/ru/chrf-word-light.png" width="760" alt="chrF засчитывает верную часть слова. Перевод «сказал» сверяется с образцом «сказала»; при каждом n от 1 до 6 все символьные n-граммы перевода есть в образце, поэтому точность равна 1, но в образце их всякий раз на одну больше (она захватывает последнюю букву), и с ростом n полнота падает. Средняя точность 1,00 и средняя полнота 0,73 дают chrF 78, а метрика, которая считает слова, видит одно неверное слово" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/04/ru/chrf-word-dark.png" width="760" alt="chrF засчитывает верную часть слова. Перевод «сказал» сверяется с образцом «сказала»; при каждом n от 1 до 6 все символьные n-граммы перевода есть в образце, поэтому точность равна 1, но в образце их всякий раз на одну больше (она захватывает последнюю букву), и с ростом n полнота падает. Средняя точность 1,00 и средняя полнота 0,73 дают chrF 78, а метрика, которая считает слова, видит одно неверное слово" loading="lazy">

В отличие от BLEU, chrF измеряет ещё и **полноту** (recall), то есть долю n-грамм образца, которую перевод воспроизвёл. Перевод, который что-нибудь пропустил, теряет в полноте, поэтому штраф за краткость chrF не нужен.

$$\mathrm{chrP} = \frac{1}{N} \sum_{n=1}^{N} \frac{m_n}{h_n}, \qquad \mathrm{chrR} = \frac{1}{N} \sum_{n=1}^{N}
\frac{m_n}{r_n}, \qquad \mathrm{chrF}_\beta = (1 + \beta^2)\, \frac{\mathrm{chrP} \cdot
\mathrm{chrR}}{\beta^2\, \mathrm{chrP} + \mathrm{chrR}}.$$

Здесь $$h_n$$ и $$r_n$$ — сколько символьных n-грамм в переводах и в образцах, а $$m_n$$ — сколько среди них общих (с отсечением, как в BLEU), и всё это просуммировано по тесту. Точность и полноту усредняют по всем длинам n-грамм, их $$N = 6$$, и сводят в F-меру, где полнота весит в $$\beta$$ раз больше точности.

В sacreBLEU взято $$\beta = 2$$, потому что при этом значении, по наблюдениям [Майи Попович (2016)](https://aclanthology.org/W16-2341/), метрика лучше всего согласуется с суждениями людей. Если n-грамм какой-нибудь длины нет вовсе, скажем, шестибуквенных в ответе из трёх букв, эту длину при усреднении пропускают.

Код повторяет формулу. Если образцов несколько, chrF в sacreBLEU для каждого предложения оставляет тот, с которым оценка выше, и `chrf_stats` делает то же самое:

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

Сначала испытаем её на слове с картинки, потом на предложении об исследовательнице, знакомом по третьему уроку, где два русских слова лишились женских окончаний:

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

За одиночное слово chrF ставит больше трёх четвертей полной оценки, а BLEU — ноль. К предложению об исследовательнице, где показана ошибка, которую модели третьего урока и вправду сделали, снисходительны обе метрики, и chrF сильнее: два неверных слова расходятся с верными только на конце.

В этом сила chrF, и в этом же её слабость. На таких вот окончаниях держится вся разница между женщиной, которая говорит о себе, и мужчиной, который говорит о ком-то другом.

На всей тестовой части снова сверимся с sacreBLEU:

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

Опять полное совпадение. Системы chrF расставляет в том же порядке, что и BLEU, только числа у неё крупнее, потому что по символам перевод совпадает с образцом полнее, чем по целым словам.

В последнем столбце стоит **chrF++**<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Popović, 2017. aclanthology.org.">5</a>]</sup>, которую в sacreBLEU включает параметр `word_order=2`. Это та же chrF, только вместе с символами она считает отдельные слова и пары слов. У нас это мало что меняет. В статье о ней для русского оказались полезны отдельные слова, а пары слов нет, и Попович предположила, что дело в богатой морфологии русского языка и свободном порядке слов.

## 6. Пятнадцать правильных ответов
{: id="6-several-references-per-sentence"}

Вернёмся к картинке, с которой начался урок. Tatoeba хранит все переводы, какие только добавили добровольцы, поэтому у многих английских предложений нашей тестовой части образцов несколько. Сколько же?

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

<img class="tfs-output" src="/assets/posts/tfs/04/ru/output-03.png" alt="У большинства предложений один образец, а у некоторых их много. Слева направо растёт число образцов у английского предложения, снизу вверх число таких предложений, шкала логарифмическая; у рекордсменов образцов 15" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>sentences with several references: 4934 of 29243</code></pre>

У рекордсменов образцы расходятся ровно в том, о чём английский умалчивает:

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

<img class="tfs-output" src="/assets/posts/tfs/04/output-04.png" alt="Пятнадцать русских переводов предложения «Are you coming alone?». Они различаются обращением на «ты» и на «вы», родом, глаголом («придёшь» или «приедешь») и порядком слов" loading="lazy">

Тест сложен из отдельных пар. Если так их и оценивать, по одной, перевод всякий раз сверяют с единственным образцом, и предложение, у которого образцов пятнадцать, система переводит один раз, а отметок получает пятнадцать. Авторы Tatoeba Challenge об этом знают. В их README сказано, что данные «неявно образуют тест с несколькими образцами, но с неверной нормировкой».

Исправить это нетрудно: надо оценить каждое английское предложение один раз, сразу по всем его образцам. Обе метрики на это рассчитаны. BLEU засчитывает n-грамму самое большее столько раз, сколько она встречается в том образце, где её больше всего, и берёт длину образца, самую близкую к длине перевода, а chrF берёт самый подходящий образец.

Наши функции принимают список образцов. sacreBLEU ждёт «потоков» (reference streams): в потоке с номером k лежат k-е образцы всех предложений, а там, где образцов меньше, стоит `None`.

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

И с несколькими образцами наши функции совпадают с sacreBLEU. Когда образцы взяты все, каждая система прибавляет около трёх пунктов BLEU и двух chrF, потому что переводу теперь достаточно совпасть с одним из способов сказать то же самое.

Порядок систем остаётся прежним, разрывы между ними тоже. На этом тесте дополнительные образцы одинаково щедры ко всем, и это хорошая новость.

Плохую вы видели на картинке в начале урока: оценка одного предложения по одному образцу может оказаться грубо неверной. Образумить её способно только усреднение по большому тесту.

## 7. COMET, или Нейросеть в судейском кресле
{: id="7-comet"}

BLEU и chrF сравнивают строки. Ни та ни другая не знает, что «возможно» и «может быть» значат одно и то же и что потерянное «не» переворачивает смысл предложения, хотя стоит всего двух букв.

**COMET**<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Rei, R., Stewart, C., Farinha, A. C., Lavie, A. (2020). COMET: A Neural Framework for MT Evaluation. EMNLP.">6</a>]</sup> от подсчётов отказалась. Это нейросеть, которую научили предсказывать, какую оценку поставил бы переводу человек, и смотрит она сразу на исходное предложение, на перевод и на образец.

Мы возьмём `Unbabel/wmt22-comet-da`, модель COMET, которая работает с образцом. Unbabel выпустила её в 2022 году, и вот она вся:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/04/ru/comet-light.png" width="760" alt="COMET целиком: три предложения, один энкодер и небольшая сеть сверху. Исходное предложение, перевод и образец читает один и тот же энкодер XLM-R large; взвешенная смесь 25 его выходов усредняется по токенам, и каждое предложение превращается в вектор из 1024 чисел, s, h и r. Сами h и r, произведения h на r и h на s и расстояния между ними составляют 6144 признака, а небольшая полносвязная сеть превращает их в одну оценку. Учили её предсказывать оценки, которые переводам ставили люди" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/04/ru/comet-dark.png" width="760" alt="COMET целиком: три предложения, один энкодер и небольшая сеть сверху. Исходное предложение, перевод и образец читает один и тот же энкодер XLM-R large; взвешенная смесь 25 его выходов усредняется по токенам, и каждое предложение превращается в вектор из 1024 чисел, s, h и r. Сами h и r, произведения h на r и h на s и расстояния между ними составляют 6144 признака, а небольшая полносвязная сеть превращает их в одну оценку. Учили её предсказывать оценки, которые переводам ставили люди" loading="lazy">

Читает предложения **XLM-R large**<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Conneau, A. et al. (2020). Unsupervised Cross-lingual Representation Learning at Scale. ACL. XLM-R.">7</a>]</sup>, энкодер трансформера вроде того, что мы собрали на втором уроке, только в 24 слоя глубиной и предобученный на текстах ста языков. Каждое из трёх предложений он читает отдельно и превращает в вектор.

Небольшая сеть сверху сопоставляет вектор перевода $$h$$ с вектором образца $$r$$ и вектором исходного предложения $$s$$. По их произведениям и расстояниям она судит, координата за координатой, насколько перевод близок по смыслу к тому и к другому.

Учили её на **прямых оценках** (direct assessment, DA) с WMT 2017–2020 годов. Так называют отметки, которые разметчики ставили переводам по шкале от 0 до 100. COMET научилась предсказывать эти отметки, а значит, переняла и вкусы тех, кто их ставил. Насколько хорошо она сходится с тщательными оценками профессионалов, спросим у неё в разделе 8.

Официальный пакет называется `unbabel-comet`, но ставить его мы не будем. Его нынешний выпуск требует numpy ниже версии 2.0 и сломал бы окружение этого ноутбука, а в отдельном, свежем, упал дважды, так и не оценив ни одного предложения. Сначала при импорте, потому что ему понадобился модуль, которого в новых `setuptools` больше нет, а потом в загрузчике данных, с нынешним PyTorch.

Написать прямой проход COMET самим быстрее, чем всё это чинить, а заодно станет видно, как метрика устроена. Начнём с её настроек, которые лежат на Hub в маленьком файле:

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

Файл читается как рецепт. `pretrained_model: xlm-roberta-large` называет энкодер. `layer: mix` и `layer_transformation: sparsemax` говорят, какие из его слоёв читает COMET, а `pool: avg` — как из предложения получается один вектор. `hidden_sizes` и `activations` описывают небольшую сеть сверху, а в `train_data` указаны прямые оценки с WMT 2017–2020 годов.

Чекпойнт занимает 2,3 ГБ, и сложены в нём тензоры. С параметром `weights_only=True` функция `torch.load` отказывается загружать что-либо, кроме тензоров и простых значений, поэтому скачанный чекпойнт не сможет запустить на вашем компьютере свой код. Вот всё, что в нём есть помимо энкодера:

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

Набралось всего две небольшие части: 25 чисел, по которым смешиваются слои XLM-R, вместе с общим множителем `gamma`, и три линейных слоя сети, которая выдаёт оценку. Тензоры `dropout_mask` и `dropout_fill` нужны только при обучении.

### Энкодер
{: id="the-encoder"}

В чекпойнте лежат веса XLM-R, какими они стали после обучения COMET. Поэтому мы соберём по файлу конфигурации пустую XLM-R large и заполним её этими весами. Токенизатор у COMET тот же, что и у самой XLM-R, в нём ничего не меняли.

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

Пропавших тензоров нет. Единственный лишний, `position_ids`, содержит таблицу позиций 0, 1, 2, …, которую новые версии `transformers` не хранят, потому что вычисляют на ходу.

### Смесь слоёв и sparsemax
{: id="a-mix-of-layers-and-sparsemax"}

`layer: mix` означает, что одним последним слоем XLM-R дело не ограничивается. COMET берёт все 25 выходов, то есть эмбеддинги и каждый из 24 слоёв, и складывает их с выученными весами. Нижние слои больше знают о словах, верхние о смысле в контексте, а сколько брать от каждого, решило обучение.

Выученные 25 чисел превращает в веса функция **sparsemax**<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Martins, A., Astudillo, R. (2016). From Softmax to Sparsemax. ICML.">8</a>]</sup>, которая заняла здесь место softmax. Как и softmax, она из любых чисел делает неотрицательные веса, которые в сумме дают 1. Но, в отличие от softmax, она умеет давать вес, равный в точности нулю:

$$\operatorname{sparsemax}(\mathbf{z})_i = \max(z_i - \tau,\ 0).$$

Здесь $$\tau$$ — тот единственный порог, при котором веса в сумме дают 1. Всё, что ниже порога, обрезается до нуля, всё, что выше, сохраняет расстояние до него. Чтобы найти $$\tau$$, числа сортируют по убыванию, $$z_{(1)} \ge z_{(2)} \ge
\dots$$. Уцелеют первые $$k$$ из них, причём $$k$$ надо взять наибольшее из тех, при которых $$1 + k\, z_{(k)} > \sum_{j \le k} z_{(j)}$$, и тогда $$\tau = \big(\sum_{j \le k} z_{(j)} - 1\big) / k$$.

```python
def sparsemax(z):
    z_sorted, _ = z.sort(descending=True)
    k = torch.arange(1, len(z) + 1, dtype=z.dtype)
    cumulative = z_sorted.cumsum(dim=0)
    survivors = (1 + k * z_sorted > cumulative).sum()  # how many weights stay above zero
    tau = (cumulative[survivors - 1] - 1) / survivors
    return (z - tau).clamp(min=0)
```

Почему сортировка даёт верный ответ, с ходу не видно, поэтому сверим её с самим определением. Найдём $$\tau$$, при котором веса в сумме дают 1, простым делением отрезка пополам, без всякой хитрости, и сравним.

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

В первом примере весь вес достаётся самому большому числу, остальные слишком от него отстали. Во втором уцелели все три. А вот как COMET поделила вес между своими 25 слоями:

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

<img class="tfs-output" src="/assets/posts/tfs/04/ru/output-05.png" alt="Сколько COMET берёт от каждого слоя. Самые большие веса у эмбеддингов и первого слоя, у слоёв 8 и 9 вес ровно ноль, а остальное распределено в основном между слоями с 13-го по 24-й" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>layers with weight exactly 0: [8, 9]
the mix is multiplied by gamma = 0.836</code></pre>

Больше всего COMET прислушивается к эмбеддингам и самым нижним слоям, двух слоёв в середине для неё будто нет, а почти всё остальное поделено между слоями верхней половины. Нижние слои несут сами слова, верхние их смысл в контексте, и метрике перевода нужно и то и другое.

### От предложений к оценке
{: id="from-sentences-to-a-score"}

Вектор предложения получают из смеси слоёв, усредняя её по токенам (заполнитель не считается). Из трёх векторов составляют признаки, как на картинке, а признаки отдают полносвязной сети из трёх линейных слоёв с $$\tanh$$ между ними. В чекпойнте слои пронумерованы вместе с дропаутом, который стоит между ними (0, 3, 6), у нас без него (0, 2, 4).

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

Исходное предложение и образец в тесте у всех систем одни и те же, поэтому каждый текст достаточно превратить в вектор один раз. `embed_all` складывает векторы в словарь Python, а `comet` только достаёт их оттуда.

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

Считает ли наш код то же, что официальный пакет? Эти пять троек оценил сам `unbabel-comet` 2.2.7, запущенный в отдельном окружении, а оценки переписаны сюда. Наши должны совпасть с ними до четвёртого знака:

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

Наш прямой проход даёт те же оценки, что и пакет, и к ним стоит присмотреться. Перевод третьего урока, где исследовательница превратилась в мужчину, отстаёт от верного всего на несколько сотых. Неверный род двух слов метрика почти не заметила.

А английское предложение, которое просто скопировали и не перевели, обошло ломаный русский второй эпохи. Твёрдой шкалы у оценок COMET тоже нет: ничто не удерживает их в пределах $$[0, 1]$$, и даже за пустую строку, то есть за молчание, дают около трети.

На всей тестовой части каждый текст превращается в вектор один раз, поэтому три системы обходятся немногим дороже одной:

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

Порядок прежний: впереди opus-mt-en-ru, за ним лучевой поиск, потом жадное декодирование. Разрывы на шкале COMET выглядят маленькими, но оценки у неё теснятся вверху, и хорошего переводчика от посредственного отделяют в среднем несколько сотых. Эти числа говорят о чём-то, только когда стоят рядом, поодиночке они бесполезны.

Вернёмся к предложению, с которого начался урок. Сверим перевод opus-mt-en-ru с каждым из пятнадцати образцов по всем трём метрикам:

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

<p class="takeaway" markdown="1">BLEU и chrF скачут вслед за словами каждого образца, от 15,97 до 35,36 и от 9,35 до 70,55. COMET считает перевод хорошим, с каким бы из пятнадцати его ни сверяли.</p>

Любимчики среди образцов есть и у COMET, те, что ближе по словам, но весь разброс у неё меньше одной десятой. Такова разница между сравнением строк и сравнением смыслов.

## 8. Что скажут профессиональные переводчики
{: id="8-metrics-against-professional-translators"}

Метрика — тоже модель, только предсказывает она суждение человека. Значит, и проверять её надо, как любую модель, на данных, которых она не видела.

Самые тщательные человеческие суждения, какие можно найти, называются **MQM**<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Источник 9: Freitag, M. et al. (2021). Experts, Errors, and Context: A Large-Scale Study of Human Evaluation for Machine Translation. TACL. MQM.">9</a>]</sup>. Профессиональные переводчики отмечают в переводе каждую ошибку, указывают её вид (искажён смысл, хромает язык, неверен термин…) и серьёзность, а оценкой служит взвешенная сумма ошибок со знаком минус. Ноль означает, что перевод безупречен.

Для соревнования метрик на WMT22<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Источник 10: Freitag, M. et al. (2022). Results of WMT22 Metrics Shared Task: Stop Using BLEU – Neural Metrics Are Better and More Robust. WMT.">10</a>]</sup> профессиональные переводчики разобрали таким способом англо-русские переводы, отрывок за отрывком: новости, соцсети, интернет-торговлю, разговоры. Опубликованы оценки 15 систем на одних и тех же отрывках, и они новее данных, на которых училась COMET (те заканчиваются 2020 годом):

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

Оценим каждую систему нашими тремя метриками. BLEU и chrF посчитаем по всем отрывкам системы сразу, а для COMET возьмём среднее её оценок по отрывкам. Рядом поставим среднюю оценку переводчиков:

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

Взгляните на верх таблицы. Любимице переводчиков, коммерческой онлайн-системе `Online-W`, по BLEU до первого места далеко.

Первое место по BLEU занимает `bleu_bestmbr`. Эту систему добавили сами организаторы, и из множества вариантов перевода она выбирает тот, у которого выше всех BLEU, если образцами считать остальные варианты. Первое место по COMET занимает `comet_bestmbr`, где тот же трюк проделан со старой версией COMET. Каждая метрика венчает на царство систему, построенную ей в угоду.

То же самое на картинке, где на каждую систему приходится по точке:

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

<img class="tfs-output" src="/assets/posts/tfs/04/ru/output-06.png" alt="Три метрики против оценок переводчиков. Каждая точка — система, слева направо растёт MQM, снизу вверх BLEU, chrF или COMET. Подписаны Online-W, первая у переводчиков, bleu_bestmbr, первая по BLEU и chrF, comet_bestmbr, первая по COMET, и M2M100_1.2B-B4, последняя у переводчиков" loading="lazy">

Всю картинку можно свести к одному числу, **доле верно упорядоченных пар** (pairwise accuracy)<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Источник 11: Kocmi, T. et al. (2021). To Ship or Not to Ship: An Extensive Evaluation of Automatic Metrics for Machine Translation. WMT. Pairwise accuracy.">11</a>]</sup>. Возьмём все пары систем и о каждой спросим, расставила ли её метрика в том же порядке, что и переводчики. Из 15 систем получается 105 пар.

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

Чаще всего с переводчиками согласна COMET, реже chrF, а реже всех BLEU. Это в миниатюре вывод соревнования метрик WMT22, где BLEU оказалась последней из 13 метрик, работающих с образцами. Тем же кончилось дело у Коцми с соавторами. Они проверили 3344 пары систем и заключили:

<blockquote class="pull" markdown="1">
Не пользуйтесь BLEU: она уступает другим метрикам, и пользовались ею чересчур часто.

<cite>Коцми и др. (2021)</cite>
</blockquote>

Всех пар, впрочем, не расставил правильно никто, даже COMET.

## 9. Переводы, испорченные нарочно
{: id="9-translations-broken-on-purpose"}

По 15 системам видно, как метрика расставляет системы целиком. *Что* именно она замечает в переводе, так не узнать. Для этого понадобятся переводы, качество которых нам известно заранее.

Хорошие найдутся в тестовой части. Если у предложения есть два разных образца, второй и будет верным переводом, который всего лишь оказался не первым. Сверим его с первым. Плохие сделаем сами: возьмём тот же первый образец, испортим его одним маленьким известным способом и сверим испорченную копию с оригиналом.

Метрика, которая понимает перевод, должна предпочесть другой верный перевод испорченной копии образца, хотя у копии с образцом общие почти все слова. Вредить будем пятью способами: выбросим «не», сделаем из Тома Джона, потеряем последнее слово, оставим английский текст без перевода или напишем е вместо ё.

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

Последний способ контрольный. В строке «ё written as е» перевод остался тем же, изменилась только типографика. Верны здесь оба перевода, поэтому, какой бы метрика ни предпочла, ошибкой это не будет. Важно, сколько она берёт за замену буквы, и это покажет вторая таблица.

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

<img class="tfs-output" src="/assets/posts/tfs/04/ru/output-07.png" alt="Как часто метрика предпочитает другой верный перевод испорченной копии. В строках пять видов порчи, в столбцах BLEU, chrF и COMET. Если пропало «не», верный перевод предпочтут в 23, 15 и 77 % случаев, если Том стал Джоном, в 15, 20 и 22 %, если нет последнего слова, в 9, 43 и 92 %, если оставлен английский, в 99, 100 и 100 %, а в контрольной строке с е вместо ё в 24, 17 и 16 %" loading="lazy">

Проще всего с английским текстом без перевода: его ловят все, потому что общих слов с образцом у него нет. Когда потеряно последнее слово, BLEU и chrF всё равно чаще предпочитают покалеченную копию, а COMET, как правило, нет.

Когда потеряно «не» и смысл перевернулся, BLEU и chrF по большей части ставят перевёрнутое предложение выше верного пересказа. COMET в большинстве случаев права, но далеко не всегда.

А Том, который стал Джоном, провёл всех троих. От BLEU и chrF другого и не ждёшь, для них это одно слово из многих. У COMET это известное слепое пятно: [Амрайн и Зеннрих (2022)](https://aclanthology.org/2022.aacl-main.83/) обнаружили, что её модели «недостаточно чувствительны к расхождениям в числах и именах собственных».

Средние оценки рассказывают о том же с другой стороны. По ним видно, во сколько обходится каждая порча в единицах каждой метрики:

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

Если верить BLEU, предложение, потерявшее «не», намного лучше верного перевода, сказанного другими словами, а е на месте ё обходится дороже, чем перевёрнутый смысл. chrF к буквам мягче, но к смыслу так же слепа.

COMET за ё почти ничего не берёт, и правильно делает. Её оценки лежат в узкой полосе, но выстроены, если не считать имён, большей частью в том порядке, какой выбрал бы читатель.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Каждая метрика к чему-нибудь слепа. Прежде чем ей довериться, выясните, к чему.
</div>

## 10. Как бутстрэп отличает успех от везения
{: id="10-the-paired-bootstrap-which-differences-are-real"}

Вернёмся к нашим системам. Все оценки выше измерены на одной тестовой части, а любой тест — лишь выборка: окажись в нём другие предложения, и числа вышли бы немного другими.

Правда ли лучевой поиск лучше жадного декодирования, или ему просто повезло с предложениями? На это может ответить сам тест.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/04/ru/bootstrap-light.png" width="760" alt="Парный бутстрэп на игрушечном тесте из 8 предложений. Из теста наугад тянут 8 предложений с возвращением, поэтому одни попадаются дважды, а другие ни разу, обе системы оценивают на одной и той же выборке и записывают разницу. На всём игрушечном тесте выигрывает A, но в некоторых выборках B. Если повторить это тысячу раз, доля выборок, где A лучше B, покажет, насколько можно быть уверенными в разнице" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/04/ru/bootstrap-dark.png" width="760" alt="Парный бутстрэп на игрушечном тесте из 8 предложений. Из теста наугад тянут 8 предложений с возвращением, поэтому одни попадаются дважды, а другие ни разу, обе системы оценивают на одной и той же выборке и записывают разницу. На всём игрушечном тесте выигрывает A, но в некоторых выборках B. Если повторить это тысячу раз, доля выборок, где A лучше B, покажет, насколько можно быть уверенными в разнице" loading="lazy">

**Парный бутстрэп**<sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Источник 12: Koehn, P. (2004). Statistical Significance Tests for Machine Translation Evaluation. EMNLP. The paired bootstrap.">12</a>]</sup> строит новые тесты из того, который у нас уже есть. Из теста наугад тянут столько же предложений, сколько в нём было, и каждое тут же возвращают на место, поэтому одни попадаются дважды, а другие ни разу. Обе системы оценивают на одной и той же выборке и записывают разницу.

Тысяча выборок даёт тысячу разниц. Что с ними делать, объяснил Филипп Кён: «Если, скажем, одна система обходит другую в 95 % случаев, мы делаем вывод, что она лучше, со статистической значимостью 95 %».

Обходится это дёшево, потому что статистику каждого предложения мы сохранили. Выборка сводится к списку номеров. Чтобы получить для неё BLEU и chrF, достаточно сложить строки с этими номерами, а COMET равна средней оценке этих предложений.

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

На всей тестовой части ни одна из этих разниц сомнений не вызывает. Лучевой поиск обходит жадное декодирование, а opus-mt-en-ru обходит нашу модель с любым из них, причём в каждой из тысячи выборок и по каждой метрике. Когда в тесте десятки тысяч предложений, надёжным становится даже один пункт BLEU.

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

<img class="tfs-output" src="/assets/posts/tfs/04/ru/output-08.png" alt="Разница между лучевым поиском и жадным декодированием в тысяче выборок. Три гистограммы, для BLEU, chrF и COMET, и каждая целиком лежит правее красной черты, которой отмечен ноль" loading="lazy">

Ни одна из тысячи разниц до нуля не дотянулась. Но и тест у нас роскошный, в статьях он часто состоит из тысячи-другой предложений. Составим из нашей тестовой части тесты поменьше и спросим бутстрэп ещё раз, как часто выигрывает лучевой поиск:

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

На сотне предложений COMET уже почти не сомневается, что лучевой поиск лучше, а BLEU на тех же самых переводах ненамного надёжнее подброшенной монеты. Чтобы догнать COMET, ей нужно ещё несколько сотен предложений.

Одно предложение даёт BLEU горстку совпавших n-грамм. Сигнал получается шумный, и, чтобы шум усреднился, предложений нужно больше. Когда тест маленький, от выбора метрики зависит, разглядите ли вы вообще что-нибудь.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Сообщайте о разнице вместе с её доверительным интервалом из бутстрэпа или не сообщайте вовсе.
</div>

## 11. Подсматривал ли соперник
{: id="11-what-opus-mt-en-ru-saw-in-training"}

В нашем сравнении осталось проверить ещё одно: для обеих ли систем этот тест действительно тест. Из своих обучающих данных мы на первом уроке убрали каждую пару, у которой есть с тестовой частью хоть одно общее предложение.

Для opus-mt-en-ru этого никто не делал. Об этом прямо сказано в правилах Tatoeba Challenge: «Нынешние модели OPUS-MT использовать нельзя, поскольку в них есть данные Tatoeba, которые могут пересекаться с тестовыми данными этого выпуска!»

В карточке модели написано, что её обучали на «opus», а рецепт обучения OPUS-MT брал в то время все корпуса, какие были в OPUS для этой пары языков. Из Tatoeba он откладывал 10 000 пар для валидации и теста, а остальное добавлял к обучающим данным.

Тот выпуск Tatoeba, который был тогда в OPUS, вышел в июле 2019 года. Скачаем его, это 15 МБ, и поищем в нём наши тестовые пары:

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

Улики серьёзные. Около четверти нашей тестовой части лежало в открытом доступе, уже нарезанное на пары для обучения, за полгода до того, как обучили opus-mt-en-ru. А рецепт отправлял в обучение все такие пары, кроме отложенных десяти тысяч.

Помогло ли это сопернику? Оценим обе части отдельно. Наша модель послужит контролем. Ни одной из этих пар она не видела, поэтому, если «виденная» часть даётся ей легче, дело в самой части, и память тут ни при чём.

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

<img class="tfs-output" src="/assets/posts/tfs/04/ru/output-09.png" alt="На парах, которые мог видеть opus-mt, оценки выше у всех. Слева BLEU, справа COMET, красным показаны пары из старого выпуска Tatoeba, серым остальные. У нашей модели с лучевым поиском BLEU 48,8 против 38,3, у opus-mt-en-ru 49,2 против 44,2" loading="lazy">

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">seen by opus-mt</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">English words</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">share with Tom</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">False</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.991</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.168</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">True</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6.166</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.228</td></tr></tbody></table></div>

На виденной части лучше справляются обе модели, причём наша выигрывает больше, чем opus-mt-en-ru, хотя ни одной пары оттуда не видела. Эта часть просто легче. Она взята из старой Tatoeba, где предложения короче, а Том встречается чаще.

На таком фоне никакой памяти у opus-mt-en-ru не заметно. На виденных парах он и вправду чуть чаще повторяет образец слово в слово, но у нашей модели прибавка ничуть не меньше.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Соперник действительно видел четверть экзамена, и это ему не помогло. Бывает, что скандал оказывается пустяком, но узнать об этом можно, только измерив.
</div>

И всё-таки утечка остаётся утечкой, поэтому в зачёт идёт сравнение на тех парах, которых opus-mt видеть не мог, с бутстрэпом из раздела 10:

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

На чистой части opus-mt-en-ru отрывается ещё сильнее, чем на всей тестовой. Объясняется это просто: виденная часть легче, и именно на ней наша модель подбирается к нему ближе всего.

## 12. Где спотыкается каждая модель
{: id="12-where-each-model-goes-wrong"}

За одним числом не разглядеть, где именно ошибки. COMET оценивает каждое предложение отдельно, поэтому тест можно отсортировать по чему угодно и следить, как меняются оценки. Начнём с длины английского предложения в токенах:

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

<img class="tfs-output" src="/assets/posts/tfs/04/ru/output-10.png" alt="Чем длиннее предложение, тем сильнее отстаёт наша модель. Слева направо растёт длина английского предложения в токенах, снизу вверх средняя оценка COMET; у opus-mt-en-ru она снижается плавно, примерно с 0,94 до 0,82, а у нашей модели и с жадным декодированием, и с лучевым поиском падает примерно с 0,92 до 0,4" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>pairs per length: {&#x27;1–5&#x27;: 3520, &#x27;6–8&#x27;: 15656, &#x27;9–11&#x27;: 10614, &#x27;12–15&#x27;: 4383, &#x27;16–20&#x27;: 1196, &#x27;21–30&#x27;: 576, &#x27;over 30&#x27;: 440}</code></pre>

opus-mt-en-ru с ростом длины сдаёт медленно. Наша модель на коротких предложениях держится с ним почти вровень, а на длинных разваливается. Она училась на Tatoeba, где длинных предложений мало (самые длинные мы на третьем уроке и вовсе выбросили), и удерживать их целиком ей никогда не приходилось.

Длинных предложений в тесте немного, и на среднем эта беда почти не сказывается. Вот поэтому средние и нужно раскладывать на части.

Как выглядят провалы? Вот переводы нашей модели с самыми низкими оценками:

```python
distinct = test.drop_duplicates("en")
worst = distinct.nsmallest(6, "COMET ours, beam")
table(worst[["en", "ours, beam", "COMET ours, beam"]])
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">en</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ours, beam</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET ours, beam</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">AlphaZero is a chess player that developed its creative style solely by playing games against itself.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Дельльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльльль</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.16</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">In the starting position of the game, White has the rooks in a1 and h1, the knights in b1 and g1, the bishops in c1 and f1, the queen in d1, and the king in e1. Its eight pawns occupy the second row of the board, from a2 to h2.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Начинаю ставить партию в паузу, у Уайру и в печь в столети и в столочке отры.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Avoid exposure to direct sunlight.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Извия экспортировку экспортивность.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.24</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A state that entrusts its protection to mercenaries will sooner or later perish, as did ancient Rome, whose inhabitants only wanted to eat and entertain themselves, and left the protection of their native land to the Germanic tribes. The latter betrayed their employers as soon as it became profitable. A real, strong enemy retreats only when all the inhabitants of the country are ready to stand up against it.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Государство, которое доверие при пристуют ко власти, или времён при при при при при при при при при изучении своих обязательствах стабибибибибиле при при при при при при при при при при при при при при при при при при при</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Australia is now considering removing humpback whales from the endangered species list because of their growing numbers.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Австралия сейчас рассматривает колосс-похимирные шапки с корпуса из-за того, что у неё реализа того, чтобы выбрасывать чисровые чисровые чистые числы из-за того, чтобы вычивать чи</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">White: rook on a1, pawn on b6, king on c8. Black: pawns on a7 and b7, king on a8, bishop on b8. White puts the opponent in zugzwang by playing the rook to a6, after which Black has only two options: take the rook on a6 or move his bishop to any other square on the diagonal b8-h2. In the first case, White advances his pawn from b6 to b7 and checkmates. In the second situation, the white rook takes the black pawn on a7, with the same result.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Бесчастный поломанный паузу, находящийся из бровку, а не полому.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td></tr></tbody></table></div>

Шахматные позиции, абзац о Древнем Риме, киты в списке вымирающих видов. Эти предложения либо длинны, либо написаны языком специалистов и на житейские фразы Tatoeba совсем не похожи. На некоторых декодер заклинивает, и он без конца твердит один слог или слово, чему первая строка таблицы свидетель. Лучевой поиск тут бессилен, потому что высокую вероятность такому повтору даёт сама модель.

Другая беда — слова, которые нашей модели попадались редко или не попадались вовсе. Для каждого тестового предложения найдём самое редкое английское слово и посчитаем, сколько раз оно встретилось в наших обучающих данных:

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

<p class="takeaway" markdown="1">Когда все слова знакомы, наша модель почти не уступает opus-mt-en-ru, 0,943 против 0,950. Когда попадается слово, которого она никогда не видела, её COMET падает до 0,569, а у соперника только до 0,852.</p>

Слово, которое встретилось ей раз-другой или ни разу, наша модель переводит наугад, а opus-mt-en-ru прочёл при обучении несравненно больше текста.

Пора и порадоваться за своих. Вот предложения, на которых наша модель обходит opus-mt-en-ru с самым большим отрывом:

```python
distinct = test.drop_duplicates("en").copy()
distinct["ours − opus-mt"] = distinct["COMET ours, beam"] - distinct["COMET opus-mt-en-ru"]
ours_higher = (distinct["ours − opus-mt"] > 0).mean()
print(f"ours scores higher on {ours_higher:.0%} of the sentences")
table(distinct.nlargest(6, "ours − opus-mt")[["en", "ours, beam", "opus-mt-en-ru"]])
```

<pre class="tfs-printed" markdown="0"><code>ours scores higher on 25% of the sentences</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">en</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ours, beam</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">opus-mt-en-ru</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I shook my head no.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я покачал головой.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я ударился головой, нет.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">What&#x27;s your name and address?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Как твоё имя и адрес?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Как вас зовут и как вас зовут?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">How often should I get an oil change?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Как часто мне следует поменять масло?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Как часто я должен получать мелочь?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Mary tried to compose herself.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мэри пыталась успокоиться.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мэри пыталась сочинить себя.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">We&#x27;re up to our ears in debt.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы по уши в долгах.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы в долгу перед нашими ушами.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom and I are bosom buddies.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы с Томом приятели.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы с Томом дружим с грудями.</td></tr></tbody></table></div>

Наша модель выигрывает примерно на четверти предложений, и самый большой отрыв у неё чаще всего на идиомах. Их opus-mt-en-ru переводит слово за словом. Закадычные друзья (*bosom buddies*) у него «дружат с грудями», тот, кто по уши в долгах (*up to our ears*), оказывается «в долгу перед нашими ушами», а Мэри, которой надо было взять себя в руки, пытается «сочинить себя».

Нашу модель этим оборотам научила Tatoeba, где они попадаются снова и снова. Дома и стены помогают: маленькая модель, обученная на подходящих данных, на своём поле обходит большую, обученную на всём подряд.

## 13. Сохраняем и публикуем
{: id="13-save-and-publish"}

На пятом уроке мы будем переделывать модель, и понадобится точка отсчёта, которую надо превзойти, то есть эти переводы и их оценки. Они отправятся на Hub небольшим набором данных: каждая тестовая пара с тремя переводами, оценка COMET для каждого из них и пометка из раздела 11.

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

## Источники
{: id="references"}

1. {:#ref-1} Marie, B., Fujita, A., Rubino, R. (2021). [Scientific Credibility of Machine Translation Research: A Meta-Evaluation of 769 Papers](https://aclanthology.org/2021.acl-long.566/). ACL. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Tiedemann, J. (2020). [The Tatoeba Translation Challenge – Realistic Data Sets for Low Resource and Multilingual MT](https://aclanthology.org/2020.wmt-1.139/). WMT. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Papineni, K., Roukos, S., Ward, T., Zhu, W.-J. (2002). [BLEU: a Method for Automatic Evaluation of Machine Translation](https://aclanthology.org/P02-1040/). ACL. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Popović, M. (2015). [chrF: character n-gram F-score for automatic MT evaluation](https://aclanthology.org/W15-3049/). WMT. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Popović, 2017. [aclanthology.org](https://aclanthology.org/W17-4770/). <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Rei, R., Stewart, C., Farinha, A. C., Lavie, A. (2020). [COMET: A Neural Framework for MT Evaluation](https://aclanthology.org/2020.emnlp-main.213/). EMNLP. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Conneau, A. et al. (2020). [Unsupervised Cross-lingual Representation Learning at Scale](https://aclanthology.org/2020.acl-main.747/). ACL. *XLM-R.* <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Martins, A., Astudillo, R. (2016). [From Softmax to Sparsemax](https://arxiv.org/abs/1602.02068). ICML. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Freitag, M. et al. (2021). [Experts, Errors, and Context: A Large-Scale Study of Human Evaluation for Machine Translation](https://aclanthology.org/2021.tacl-1.87/). TACL. *MQM.* <a class="ref-back" href="#cite-9" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} Freitag, M. et al. (2022). [Results of WMT22 Metrics Shared Task: Stop Using BLEU – Neural Metrics Are Better and More Robust](https://aclanthology.org/2022.wmt-1.2/). WMT. <a class="ref-back" href="#cite-10" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} Kocmi, T. et al. (2021). [To Ship or Not to Ship: An Extensive Evaluation of Automatic Metrics for Machine Translation](https://aclanthology.org/2021.wmt-1.57/). WMT. *Доля верно упорядоченных пар.* <a class="ref-back" href="#cite-11" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Koehn, P. (2004). [Statistical Significance Tests for Machine Translation Evaluation](https://aclanthology.org/W04-3250/). EMNLP. *Парный бутстрэп.* <a class="ref-back" href="#cite-12" aria-label="Вернуться к тексту">&#8617;</a>
13. {:#ref-13} Post, M. (2018). [A Call for Clarity in Reporting BLEU Scores](https://aclanthology.org/W18-6319/). WMT. *sacreBLEU и подписи к оценкам.*
14. {:#ref-14} Popović, M. (2016). [chrF deconstructed: β parameters and n-gram weights](https://aclanthology.org/W16-2341/). WMT. *Почему β = 2.*
15. {:#ref-15} Rei, R. et al. (2022). [COMET-22: Unbabel-IST 2022 Submission for the Metrics Shared Task](https://aclanthology.org/2022.wmt-1.52/). WMT. *Модель wmt22-comet-da.*
16. {:#ref-16} Kocmi, T. et al. (2024). [Findings of the WMT24 General Machine Translation Shared Task: The LLM Era Is Here but MT Is Not Solved Yet](https://aclanthology.org/2024.wmt-1.1/). WMT.
17. {:#ref-17} Amrhein, C., Sennrich, R. (2022). [Identifying Weaknesses in Machine Translation Metrics Through Minimum Bayes Risk Decoding: A Case Study for COMET](https://aclanthology.org/2022.aacl-main.83/). AACL. *COMET и имена собственные.*
18. {:#ref-18} Zouhar, V. et al. (2024). [Pitfalls and Outlooks in Using COMET](https://aclanthology.org/2024.wmt-1.121/). WMT.
19. {:#ref-19} Tiedemann, J., Thottingal, S. (2020). [OPUS-MT: Building open translation services for the World](https://aclanthology.org/2020.eamt-1.61/). EAMT.
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformers-from-scratch-03-training/">← Урок 3. Учим трансформер переводить</a> <a href="/blog/2026/transformers-from-scratch-05-llama/">Урок 5. Что Llama изменила в трансформере →</a></p>

{% endraw %}
