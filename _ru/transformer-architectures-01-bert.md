---
layout: post
lang: ru
permalink: /ru/blog/2026/transformer-architectures-01-bert/
title: "BERT с нуля и зачем ему понадобилась маска"
date: 2026-02-27 10:00:00
last_updated: 2026-11-02
description: "BERT учили угадывать закрытые слова, и с ним поиск Google стал лучше понимать запросы. Собираем его на PyTorch и ищем с ним персональные данные в документах"
tags: [transformer-architectures, bert, nlp, transformer, pytorch, ner]
categories: machine-learning
thumbnail: /assets/posts/arch/01/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/01/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Архитектуры трансформеров от BERT до диффузии</strong> · урок 1 из 15 · <a href="/teaching/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-01-bert">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a01_bert.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">код на GitHub</a></p>

Человек пишет в поиск: «2019 brazil traveler to usa need a visa». Он едет из Бразилии в США и хочет знать, нужна ли ему виза. До октября 2019 года Google не обращал внимания на слово *to* («в») и показывал страницы для американцев, которые едут в Бразилию. Почти то же самое, только наоборот.

Потом поиск научился читать запрос как предложение и понял, кто куда едет. В Google назвали это «самым большим скачком вперёд за последние пять лет»<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Nayak, P. (2019). Understanding searches better than ever before. Google, 25 October 2019.">1</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/01/ru/hero-light.png" width="760" alt="Один и тот же запрос можно прочесть двумя способами. Если видеть в нём набор ключевых слов brazil, traveler, usa и visa, подойдут страницы для американцев, которые едут в Бразилию. Если читать его как предложение, слово to связывает traveler и usa, и в США едет бразилец" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/01/ru/hero-dark.png" width="760" alt="Один и тот же запрос можно прочесть двумя способами. Если видеть в нём набор ключевых слов brazil, traveler, usa и visa, подойдут страницы для американцев, которые едут в Бразилию. Если читать его как предложение, слово to связывает traveler и usa, и в США едет бразилец" loading="lazy">

Всё это благодаря модели **BERT**, которую Google опубликовал годом раньше<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Devlin, J., Chang, M.-W., Lee, K., &amp; Toutanova, K. (2018). BERT: pre-training of deep bidirectional transformers for language understanding. NAACL 2019.">2</a>]</sup>. Это энкодер трансформера, мы собирали его в первом курсе. Сначала он читает книги и Википедию, где часть слов закрыта маской, и учится угадывать закрытые слова. А потом его доучивают под нужную задачу на нескольких тысячах примеров.

Один раз предобучили, а дообучай сколько хочешь. Следующие четыре года так работала большая часть обработки языка (NLP). Да и сегодня энкодеры размером с BERT сортируют, размечают и ищут изрядную долю всех текстов на свете, потому что они маленькие и быстрые.

**Что мы сделаем**

1. Выясним, почему языковой модели нельзя просто разрешить читать в обе стороны и чем помогает маска.
2. Посчитаем, на что уходят 110 миллионов параметров BERT-base.
3. Напишем BERT на PyTorch, загрузим в него веса Google и сверим ответы с Hugging Face.
4. Проверим, что он знает о фактах, грамматике и отрицании и про кого пишет «он», а про кого «она».
5. Посмотрим, куда смотрят его головы внимания и почему столько голов смотрит на `[SEP]`.
6. Дообучим BERT искать имена, адреса и номера счетов в финансовых документах. Сравним его с регулярными выражениями и с такой же сетью без предобучения.

**Что понадобится**: видеокарта. В Kaggle её включают в меню *Settings → Accelerator → GPU*, а в Colab в меню *Runtime → Change runtime type → T4 GPU*.

Ноутбук скачает две версии BERT-base, по 440 МБ каждая. Uncased не различает заглавные и строчные буквы, cased различает. Ещё он скачает синтетические финансовые документы. Дообучать будем семь моделей, на T4 всё вместе займёт около часа.

## Подготовка
{: id="setup"}

Маленький пакет `tfs` рисует графики и подсвечивает токены. Всё, чему учит урок, написано в самом ноутбуке.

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
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import get_safetensors_metadata, hf_hub_download
from IPython.display import HTML, display
from safetensors.torch import load_file
from tfs.viz import heatmap
from transformers import AutoTokenizer, BertForMaskedLM

import warnings

# mixed precision skips a step when a gradient overflows; PyTorch reports it as a warning
warnings.filterwarnings("ignore", message="Detected call of `lr_scheduler.step")
SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda" or SMOKE, "This lesson fine-tunes BERT seven times: use a GPU."
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Как читать в обе стороны и не подглядывать
{: id="1-reading-in-both-directions"}

До BERT сеть получала слова в виде таблицы векторов, например из word2vec. На каждое слово там один вектор. Поэтому у *bank* он одинаковый и в «the bank raised its rates» (банк поднял ставки), и в «we sat on the river bank» (мы сидели на берегу реки). Банк это или берег, сеть должна догадаться сама, а размеченных примеров у неё мало.

Тут помогает языковая модель. Она учится предсказывать следующее слово на обычном тексте, которого сколько угодно. Её скрытое состояние на каждой позиции зависит от всех слов, которые стояли раньше, так что вектор слова *bank* получается уже с учётом соседей.

В 2018 году так сделали в двух моделях. Для ELMo обучили две рекуррентные сети, одна читала слева направо, другая справа налево, и склеили их состояния<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Peters, M. E., Neumann, M., Iyyer, M., Gardner, M., Clark, C., Lee, K., &amp; Zettlemoyer, L. (2018). Deep contextualized word representations. NAACL 2018.">3</a>]</sup>. OpenAI в первой GPT обошлась одним направлением: декодер трансформера читал слева направо, а потом его дообучали под каждую задачу<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Radford, A., Narasimhan, K., Salimans, T., &amp; Sutskever, I. (2018). Improving language understanding by generative pre-training. OpenAI.">4</a>]</sup>.

Только вот сразу в обе стороны не читала ни та, ни другая. В «the bank of the river was steep» (берег реки был крутым) река стоит после слова *bank*, и модель, которая читает слева направо, узнаёт о ней слишком поздно. В ELMo направлений два, но каждая половина читает в свою сторону, а соединяют их только на выходе.

Почему бы тогда не обучить одну модель, которая читает сразу в обе стороны? Потому что она увидит ответ. Девлин с соавторами объяснили это так:

<blockquote class="pull" markdown="1">
Если учитывать контекст с обеих сторон, каждое слово сможет окольным путём «увидеть само себя», и угадать его многослойной модели не составит никакого труда.

<cite>Девлин и др., 2018</cite>
</blockquote>

Попросите модель предсказать пятое слово и разрешите на него смотреть, и она его просто скопирует. Запретить это в первом слое мало. Шестое слово в первом слое посмотрит на пятое, а во втором слое пятое посмотрит на шестое и увидит там само себя.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/01/ru/readers-light.png" width="760" alt="Учиться на сыром тексте можно тремя способами. GPT предсказывает каждое слово по словам, стоящим до него. У ELMo одна модель читает слева направо, другая справа налево, а соединяют их только на выходе. BERT прячет слово под маской и в каждом слое предсказывает его по обеим сторонам сразу" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/01/ru/readers-dark.png" width="760" alt="Учиться на сыром тексте можно тремя способами. GPT предсказывает каждое слово по словам, стоящим до него. У ELMo одна модель читает слева направо, другая справа налево, а соединяют их только на выходе. BERT прячет слово под маской и в каждом слое предсказывает его по обеим сторонам сразу" loading="lazy">

Помог приём 1953 года. Уилсон Тейлор проверял тогда, легко ли читается текст: вычёркивал каждое пятое слово и просил людей заполнить пропуски. Он назвал это **клоуз-процедурой** (cloze procedure)<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Taylor, W. L. (1953). &quot;Cloze procedure&quot;: a new tool for measuring readability. Journalism Quarterly, 30(4), 415–433.">5</a>]</sup>.

С BERT делают то же самое. Часть слов в тексте заменяют служебным токеном `[MASK]`, и модель учится их восстанавливать. Спрятанного слова на входе нет, поэтому увидеть само себя оно не может, и каждому слою можно смотреть в обе стороны. Авторы назвали это **маскированной языковой моделью** (masked language model, MLM).

Правда, и текста для этого нужно больше. Модель, которая читает слева направо, учится на каждом слове, а BERT только на тех 15 %, которые от него спрятали.

Google мог себе это позволить. BERT-base учили четыре дня на 16 чипах TPU, на книгах и английской Википедии, всего 3,3 млрд слов. Повторять это мы не будем. Сеть напишем сами, а веса возьмём готовые.

## 2. Из чего состоит BERT
{: id="2-the-blueprint"}

Веса BERT-base лежат на Hugging Face Hub, а его конфигурация помещается в несколько сотен байтов:

```python
BERT = "google-bert/bert-base-uncased"
with open(hf_hub_download(BERT, "config.json")) as f:
    config = json.load(f)

FIELDS = ["num_hidden_layers", "hidden_size", "num_attention_heads", "intermediate_size",
          "hidden_act", "max_position_embeddings", "type_vocab_size", "vocab_size",
          "layer_norm_eps"]
table(pd.DataFrame({"setting": FIELDS, "value": [str(config[name]) for name in FIELDS]}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">setting</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">value</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">num_hidden_layers</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">12</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">hidden_size</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">768</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">num_attention_heads</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">12</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">intermediate_size</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3072</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">hidden_act</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">gelu</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">max_position_embeddings</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">512</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">type_vocab_size</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vocab_size</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">30522</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">layer_norm_eps</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1e-12</td></tr></tbody></table></div>

Здесь двенадцать слоёв шириной 768, в каждом 12 голов внимания и полносвязная часть, которая вчетверо шире самого слоя.

От энкодера 2017 года BERT отличается немногим. Вместо ReLU стоит GELU. Векторы позиций раньше вычисляли по синусоидам, а теперь их выучивают. И к эмбеддингам слова и позиции добавился третий, **сегмент**. Он показывает, из какого предложения токен, из первого или из второго.

За один раз BERT читает не больше 512 токенов. В разделе 7 нам это ещё помешает.

В начале файла с весами записаны названия и размеры всех тензоров, и Hub отдаёт эту часть отдельно, без самих весов. Посчитаем по ней, где сколько параметров. В списке будут головы предобучения и пулер. Это небольшие слои над последним слоем BERT, к головам внимания они отношения не имеют.

```python
metadata = get_safetensors_metadata(BERT)
tensors = {}
for file_metadata in metadata.files_metadata.values():
    for name, info in file_metadata.tensors.items():
        tensors[name] = info.shape


def part_of(name):
    if name == "bert.embeddings.word_embeddings.weight":
        return "word embeddings"
    if name.startswith("bert.embeddings."):
        return "positions, segments, norm"
    if ".attention." in name:
        return "attention, 12 layers"
    if ".intermediate." in name or ".output." in name:
        return "feed-forward, 12 layers"
    if name.startswith("bert.pooler."):
        return "pooler"
    return "pre-training heads"


parts = {}
for name, shape in tensors.items():
    parts[part_of(name)] = parts.get(part_of(name), 0) + math.prod(shape)
total = sum(parts.values())
print(f"{len(tensors)} tensors, {total:,} parameters")

fig, ax = plt.subplots(figsize=(6.4, 2.9))
names = list(parts)[::-1]
ax.barh(names, [parts[n] / 1e6 for n in names], color=COLORS["enc"])
for k, n in enumerate(names):
    label = f"{parts[n] / 1e6:.1f}M"
    ax.text(parts[n] / 1e6 + 0.8, k, label, va="center", color=COLORS["muted"])
ax.set_title("Where BERT-base's parameters live")
ax.set_xlabel("millions of parameters")
ax.grid(axis="y", visible=False)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>206 tensors, 110,106,428 parameters</code></pre>

<img class="tfs-output" src="/assets/posts/arch/01/ru/output-01.png" alt="Больше половины параметров BERT-base приходится на полносвязные слои. Там их 56,7 млн, во внимании 28,4 млн, в эмбеддингах слов 23,4 млн, в головах предобучения и в пулере по 0,6 млн, в позициях, сегментах и нормализации 0,4 млн" loading="lazy">

Эмбеддинги слов занимают пятую часть модели, столько же, сколько три её слоя из двенадцати. Это по строке из 768 чисел на каждую из 30 522 записей словаря. Поэтому многоязычный BERT со словарём на 104 языка больше английского, хотя слои у них одинаковые.

У нормализации в этом файле числа называются `gamma` и `beta`, а в PyTorch это `weight` и `bias`. Google обучал BERT в TensorFlow, вот имена и остались старые.

А матрицы, которая предсказывала бы спрятанное слово, в файле нет вообще. Она и не нужна: модель сравнивает своё скрытое состояние с той же таблицей эмбеддингов, из которой берёт слова на входе.

## 3. Что видит BERT вместо слов
{: id="3-wordpiece-and-what-goes-in"}

Токенизатор у BERT свой, **WordPiece**. Словарь для него строят почти так же, как для BPE из первого урока первого курса: склеивают частые кусочки. Только BPE берёт самую частую пару, а WordPiece ту, которая встречается вместе намного чаще, чем получилось бы случайно. Кусочки, которые продолжают слово, помечены знаками `##`. Вот что BERT получает вместо двух предложений:

```python
tokenizer = AutoTokenizer.from_pretrained(BERT)
pair = tokenizer("The bank raised its rates.", "We sat on the river bank, unbothered.")
tokens = tokenizer.convert_ids_to_tokens(pair["input_ids"])
token_chips([tokens], ids=[pair["input_ids"]], mark_spaces=False, max_width=620,
            strong=lambda row, col, token: token in ("[CLS]", "[SEP]"))
print("segments:", pair["token_type_ids"])
```

<pre class="tfs-printed" markdown="0"><code>segments: [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]</code></pre>

<img class="tfs-output" src="/assets/posts/arch/01/output-02.png" alt="Два предложения приходят в BERT одной цепочкой токенов. Под каждой плашкой номер токена в словаре. Служебные [CLS] и [SEP] закрашены, слово unbothered разрезано на un, ##bot и ##hered" loading="lazy">

Слово *unbothered* («невозмутимо») встречалось редко, и своего токена у него нет, поэтому оно записано по кусочкам.

С `[CLS]` начинается каждый вход. По идее авторов, последнее скрытое состояние этого токена описывает весь текст, и по одному этому вектору текст можно классифицировать. А `[SEP]` ставят в конце каждого предложения.

Номера сегментов, 0 у первого предложения и 1 у второго, нужны для второй задачи, на которой учили BERT. Это **предсказание следующего предложения** (next sentence prediction). В половине обучающих пар предложения правда шли подряд, в другой половине второе брали наугад, и BERT должен был их различать. Толку от этого почти никакого, и в RoBERTa из следующего урока эту задачу выбросили.

Сейчас у нас *uncased* BERT: он переводит все буквы в строчные и убирает диакритические знаки. *Cased* этого не делает. Посмотрим, что у них получится с испанской фамилией:

```python
cased_tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-cased")
name = "Eufemia Gordillo-Pagès"
token_chips([tokenizer.tokenize(name), cased_tokenizer.tokenize(name)],
            labels=["uncased", "cased"], max_width=620)
```

<img class="tfs-output" src="/assets/posts/arch/01/output-03.png" alt="Без заглавных букв и диакритики конец испанской фамилии превращается в английское слово. Имя Eufemia Gordillo-Pagès разрезали токенизаторы uncased и cased: у первого оно кончается токеном pages, у второго кусочками Pa, ##g и ##ès" loading="lazy">

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Осторожно</p>

Если модель читает запросы, набранные наспех, строчные буквы ей помогают. А если она ищет имена, мешают. Заглавные пропали, è стала обычной e, и конец фамилии превратился в английское слово *pages* («страницы»).
</div>

В разделе 7 мы будем искать как раз имена, поэтому там возьмём cased.

У каждого токена три выученных вектора: для слова, для позиции и для сегмента. В сеть идёт их сумма:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/01/ru/inputs-light.png" width="760" alt="Вход каждого токена складывается из трёх выученных векторов. Это эмбеддинг слова, эмбеддинг позиции от 0 до 511 и эмбеддинг сегмента A или B, а сумма проходит через LayerNorm" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/01/ru/inputs-dark.png" width="760" alt="Вход каждого токена складывается из трёх выученных векторов. Это эмбеддинг слова, эмбеддинг позиции от 0 до 511 и эмбеддинг сегмента A или B, а сумма проходит через LayerNorm" loading="lazy">

## 4. BERT на PyTorch
{: id="4-bert-in-pytorch"}

Начнём с эмбеддингов: берём по строке из трёх таблиц, складываем и нормализуем. Dropout при обучении обнуляет случайную часть чисел, а в режиме `eval()` ничего не делает.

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

    def forward(self, ids, segments):
        positions = torch.arange(ids.shape[1], device=ids.device)
        x = self.words(ids) + self.positions(positions) + self.segments(segments)
        return self.dropout(self.norm(x))
```

Самовнимание мы уже писали в первом курсе. Каузальной маски, которая закрывает будущее, здесь нет. Каждый токен смотрит на все остальные, ради этого всё и затевали.

Маска осталась одна. Она закрывает токены-заполнители (padding), которыми предложения в батче доводят до одной длины. На таких позициях `padding` равен `True`, их оценки перед softmax превращаются в $$-\infty$$, и веса получаются нулевые. Ещё слой умеет возвращать веса внимания, они понадобятся в разделе 6.

```python
class SelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config["hidden_size"]
        self.heads = config["num_attention_heads"]
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.out = nn.Linear(d, d)
        self.dropout = nn.Dropout(config["attention_probs_dropout_prob"])

    def split(self, x):
        batch, length, d = x.shape
        return x.view(batch, length, self.heads, d // self.heads).transpose(1, 2)

    def forward(self, x, padding, keep_weights=False):
        q, k, v = self.split(self.q(x)), self.split(self.k(x)), self.split(self.v(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        scores = scores.masked_fill(padding[:, None, None, :], float("-inf"))
        weights = scores.softmax(dim=-1)
        y = self.dropout(weights) @ v
        y = y.transpose(1, 2).reshape(x.shape)
        return self.out(y), (weights if keep_weights else None)
```

BERT нормализует числа *после* того, как прибавит остаточную связь, как трансформер 2017 года. В моделях из следующих уроков нормализация будет стоять раньше.

В полносвязной части работает GELU, $$\text{GELU}(x) = x\,\Phi(x)$$, где $$\Phi$$ — функция распределения стандартной нормальной величины. Это почти ReLU, только без резкого угла в нуле. Небольшие отрицательные числа она не обнуляет, а уменьшает.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/01/ru/layer-light.png" width="760" alt="Слой BERT нормализует числа после каждого сложения. Сначала идёт самовнимание, за ним dropout, сложение со входом и LayerNorm, потом полносвязная сеть 768 → 3072 → 768 с GELU, снова dropout, сложение и LayerNorm. Обе нормализации стоят на главном пути" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/01/ru/layer-dark.png" width="760" alt="Слой BERT нормализует числа после каждого сложения. Сначала идёт самовнимание, за ним dropout, сложение со входом и LayerNorm, потом полносвязная сеть 768 → 3072 → 768 с GELU, снова dropout, сложение и LayerNorm. Обе нормализации стоят на главном пути" loading="lazy">

```python
class Layer(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, eps = config["hidden_size"], config["layer_norm_eps"]
        self.attention = SelfAttention(config)
        self.norm1 = nn.LayerNorm(d, eps=eps)
        self.up = nn.Linear(d, config["intermediate_size"])
        self.down = nn.Linear(config["intermediate_size"], d)
        self.norm2 = nn.LayerNorm(d, eps=eps)
        self.dropout = nn.Dropout(config["hidden_dropout_prob"])

    def forward(self, x, padding, keep_weights=False):
        a, weights = self.attention(x, padding, keep_weights)
        x = self.norm1(x + self.dropout(a))
        f = self.down(F.gelu(self.up(x)))
        x = self.norm2(x + self.dropout(f))
        return x, weights


class Bert(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embeddings = Embeddings(config)
        n_layers = config["num_hidden_layers"]
        self.layers = nn.ModuleList(Layer(config) for _ in range(n_layers))

    def forward(self, ids, segments, padding, keep_weights=False):
        x = self.embeddings(ids, segments)
        attention = []
        for layer in self.layers:
            x, weights = layer(x, padding, keep_weights)
            attention.append(weights)
        return x, attention
```

Голова, которая угадывает спрятанные слова, маленькая: линейный слой, GELU, LayerNorm, потом скалярное произведение с каждой строкой таблицы эмбеддингов и своё смещение (bias) для каждого слова. Таблицу никто не копирует. Голова берёт тот же `nn.Embedding`, что и вход модели, поэтому вместе с головой обучаются и эмбеддинги.

```python
class MaskedLMHead(nn.Module):
    def __init__(self, config, words):
        super().__init__()
        d = config["hidden_size"]
        self.dense = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d, eps=config["layer_norm_eps"])
        self.words = words  # the input embeddings, shared
        self.bias = nn.Parameter(torch.zeros(config["vocab_size"]))

    def forward(self, h):
        h = self.norm(F.gelu(self.dense(h)))
        return h @ self.words.weight.T + self.bias


class MaskedLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.bert = Bert(config)
        self.head = MaskedLMHead(config, self.bert.embeddings.words)

    def forward(self, ids, segments, padding):
        h, _ = self.bert(ids, segments, padding)
        return self.head(h)
```

Теперь загрузим веса. Имена у нас не такие, как у Google, поэтому сначала запишем, какой его тензор куда попадёт. Если для какого-то нашего тензора пары не найдётся, код остановится с ошибкой. А лишнее в файле Google он пропустит молча:

```python
def google_names(config):
    names = {
        "bert.embeddings.words.weight": "bert.embeddings.word_embeddings.weight",
        "bert.embeddings.positions.weight": "bert.embeddings.position_embeddings.weight",
        "bert.embeddings.segments.weight": "bert.embeddings.token_type_embeddings.weight",
        "bert.embeddings.norm.weight": "bert.embeddings.LayerNorm.gamma",
        "bert.embeddings.norm.bias": "bert.embeddings.LayerNorm.beta",
        "head.dense.weight": "cls.predictions.transform.dense.weight",
        "head.dense.bias": "cls.predictions.transform.dense.bias",
        "head.norm.weight": "cls.predictions.transform.LayerNorm.gamma",
        "head.norm.bias": "cls.predictions.transform.LayerNorm.beta",
        "head.words.weight": "bert.embeddings.word_embeddings.weight",  # the shared table
        "head.bias": "cls.predictions.bias",
    }
    layer_parts = {
        "attention.q": "attention.self.query", "attention.k": "attention.self.key",
        "attention.v": "attention.self.value", "attention.out": "attention.output.dense",
        "up": "intermediate.dense", "down": "output.dense",
    }
    norms = {"norm1": "attention.output.LayerNorm", "norm2": "output.LayerNorm"}
    for i in range(config["num_hidden_layers"]):
        ours, theirs = f"bert.layers.{i}.", f"bert.encoder.layer.{i}."
        for a, b in layer_parts.items():
            names[ours + a + ".weight"] = theirs + b + ".weight"
            names[ours + a + ".bias"] = theirs + b + ".bias"
        for a, b in norms.items():
            names[ours + a + ".weight"] = theirs + b + ".gamma"
            names[ours + a + ".bias"] = theirs + b + ".beta"
    return names


def load_masked_lm(repo):
    with open(hf_hub_download(repo, "config.json")) as f:
        config = json.load(f)
    weights = load_file(hf_hub_download(repo, "model.safetensors"))
    model = MaskedLM(config)
    state = {ours: weights[theirs] for ours, theirs in google_names(config).items()}
    model.load_state_dict(state, strict=True)
    return model, config


mlm, config = load_masked_lm(BERT)
mlm = mlm.to(device).eval()
print(f"loaded {sum(p.numel() for p in mlm.parameters()):,} parameters into our model")
```

<pre class="tfs-printed" markdown="0"><code>loaded 109,514,298 parameters into our model</code></pre>

Лишними оказались пулер, который сжимает весь вход в один вектор, и голова предсказания следующего предложения. Вместе в них около 0,6 млн параметров, и нужны они только для той самой второй задачи.

Проверим, что наша модель считает то же, что и модель Google. Сравним её с `BertForMaskedLM` из Hugging Face: дадим обеим одни и те же два предложения и посмотрим на скрытые состояния последнего слоя и на оценки каждого слова словаря:

```python
reference = BertForMaskedLM.from_pretrained(BERT).to(device).eval()
check = tokenizer(["The bank raised its rates.", "We sat on the river bank, unbothered."],
                  padding=True, return_tensors="pt").to(device)
padding = check["attention_mask"] == 0
with torch.no_grad():
    theirs = reference(**check, output_hidden_states=True)
    hidden, _ = mlm.bert(check["input_ids"], check["token_type_ids"], padding)
    logits = mlm.head(hidden)

real = ~padding  # padded positions hold numbers nobody reads
hidden_gap = (hidden - theirs.hidden_states[-1])[real].abs().max().item()
logits_gap = (logits - theirs.logits)[real].abs().max().item()
print(f"largest difference, hidden states: {hidden_gap:.1e}")
print(f"largest difference, word scores:   {logits_gap:.1e}")
assert hidden_gap < 1e-3 and logits_gap < 1e-2
del reference
```

<pre class="tfs-printed" markdown="0"><code>largest difference, hidden states: 8.4e-05
largest difference, word scores:   1.1e-04</code></pre>

Небольшая разница набралась из-за округления: две реализации складывают одни и те же числа в разном порядке. Так что наши восемьдесят строк и есть BERT.

## 5. Заполняем пропуски
{: id="5-filling-in-the-blanks"}

При предобучении в каждой последовательности наугад выбирают 15 % токенов (кроме `[CLS]` и `[SEP]`) и просят модель их восстановить. Можно было бы все их заменить на `[MASK]`. Но тогда модель решит, что стараться надо только там, где стоит `[MASK]`, а при дообучении его вообще не бывает.

Поэтому правило хитрее, и потом его переняли многие модели, похожие на BERT. 80 % выбранных токенов превращаются в `[MASK]`, 10 % в случайный токен, а ещё 10 % остаются как были. Какие токены настоящие, модель не знает, поэтому угадывать ей приходится на каждой позиции.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/01/ru/masking-light.png" width="760" alt="Что происходит с выбранными токенами по правилу 80/10/10. Для предсказания выбирают 15 % всех токенов. Из них 80 % заменяют токеном [MASK], 10 % случайным словом, 10 % не трогают, а угадать исходное слово модель должна на всех этих позициях" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/01/ru/masking-dark.png" width="760" alt="Что происходит с выбранными токенами по правилу 80/10/10. Для предсказания выбирают 15 % всех токенов. Из них 80 % заменяют токеном [MASK], 10 % случайным словом, 10 % не трогают, а угадать исходное слово модель должна на всех этих позициях" loading="lazy">

```python
def mask_tokens(ids, special, generator, rate=0.15):
    chosen = (torch.rand(ids.shape, generator=generator) < rate) & ~special
    labels = ids.clone()
    labels[~chosen] = -100  # the loss ignores positions that weren't picked
    roll = torch.rand(ids.shape, generator=generator)
    masked = ids.clone()
    masked[chosen & (roll < 0.8)] = tokenizer.mask_token_id
    swap = chosen & (roll >= 0.8) & (roll < 0.9)
    random_ids = torch.randint(len(tokenizer), ids.shape, generator=generator)
    masked[swap] = random_ids[swap]
    return masked, labels


TEXT = ("In October 2019 Google changed the way its search engine reads queries. The old "
        "system treated the little word to as noise and returned results about American "
        "citizens travelling to Brazil, which is the other way around. The new one "
        "understood that the traveller goes from Brazil to the United States.")
encoded = tokenizer(TEXT, return_tensors="pt", return_special_tokens_mask=True)
ids = encoded["input_ids"]
special = encoded["special_tokens_mask"].bool()
generator = torch.Generator().manual_seed(7)
masked, labels = mask_tokens(ids, special, generator)
before = tokenizer.convert_ids_to_tokens(ids[0])
after = tokenizer.convert_ids_to_tokens(masked[0])
token_chips([before, after], labels=["original", "input"], max_width=640,
            strong=lambda row, col, token: bool(labels[0, col] != -100))
```

<img class="tfs-output" src="/assets/posts/arch/01/ru/output-05.png" alt="Тёмным выделены токены, которые модели предстоит угадать. Сверху исходный текст, снизу то, что получит модель: the, american, goes, from и united сменились на [MASK], а system выбран, но оставлен как был" loading="lazy">

Функция потерь смотрит только на выделенные позиции. Повторим этот текст 4000 раз и проверим, получаются ли доли такими, как в правиле:

```python
many = ids.repeat(4000, 1)
masked_many, labels_many = mask_tokens(many, special.repeat(4000, 1), generator)
picked = labels_many != -100
print(f"picked for prediction: {picked.float().mean():.1%} of all tokens")
became_mask = (masked_many[picked] == tokenizer.mask_token_id).float().mean()
unchanged = (masked_many[picked] == many[picked]).float().mean()
print(f"  became [MASK]:   {became_mask:.1%}")
print(f"  left unchanged:  {unchanged:.1%}")
print(f"  became another:  {1 - became_mask - unchanged:.1%}")
```

<pre class="tfs-printed" markdown="0"><code>picked for prediction: 14.4% of all tokens
  became [MASK]:   79.9%
  left unchanged:  10.3%
  became another:  9.9%</code></pre>

Выбрали чуть меньше 15 %, потому что `[CLS]` и `[SEP]` трогать нельзя. Остальные доли тоже немного отличаются, ведь каждый токен выбирают случайно.

Функция потерь здесь — перекрёстная энтропия по всему словарю, посчитанная на выбранных позициях. Посмотрим, что дали четыре дня предобучения. Текст возьмём такой, которого BERT видеть не мог, это пересказ начала нашего урока. И сравним BERT с такой же сетью до обучения, со случайными весами:

```python
def masked_lm_loss(model, ids, special, repeats=20):
    generator = torch.Generator().manual_seed(0)
    losses = []
    for _ in range(repeats):
        masked, labels = mask_tokens(ids, special, generator)
        segments = torch.zeros_like(masked)
        padding = torch.zeros_like(masked, dtype=torch.bool)
        with torch.no_grad():
            logits = model(masked.to(device), segments.to(device), padding.to(device))
        loss = F.cross_entropy(logits.view(-1, logits.shape[-1]).float(),
                               labels.view(-1).to(device), ignore_index=-100)
        losses.append(loss.item())
    return sum(losses) / len(losses)


def init_like_bert(module):  # how BERT started: small random weights
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, std=0.02)
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)
    if isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


untrained = MaskedLM(config)
untrained.apply(init_like_bert)
untrained = untrained.to(device).eval()
print(f"random weights:  loss {masked_lm_loss(untrained, ids, special):.2f}")
print(f"BERT's weights:  loss {masked_lm_loss(mlm, ids, special):.2f}")
print(f"guessing uniformly among {len(tokenizer):,} tokens: {math.log(len(tokenizer)):.2f}")
del untrained
```

<pre class="tfs-printed" markdown="0"><code>random weights:  loss 10.33
BERT&#x27;s weights:  loss 3.00
guessing uniformly among 30,522 tokens: 10.33</code></pre>

Потеря $$L$$ значит, что правильное слово получает от модели вероятность $$e^{-L}$$, если усреднять геометрически. При потере 3,00 это около 5 %, при 10,33 около 0,003 %. Сеть без обучения просто выбирает из словаря наугад.

<p class="takeaway" markdown="1">За четыре дня предобучения потеря упала с 10,33 до 3,00. Спрятанному слову BERT даёт в среднем около 5 %, это в полторы тысячи раз больше, чем при выборе наугад. А ведь этот текст написан через годы после его обучения.</p>

Теперь BERT можно расспрашивать: даём ему предложение с пропуском и смотрим, что он запомнил из книг и Википедии. Петрони с соавторами показали так, что он хранит «знания об отношениях, не уступающие тем, что добывают традиционные методы NLP»<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Petroni, F., Rocktäschel, T., Lewis, P., Bakhtin, A., Wu, Y., Miller, A. H., &amp; Riedel, S. (2019). Language models as knowledge bases? EMNLP 2019.">6</a>]</sup>. А мы спросим вот о чём:

```python
def fill_mask(text, k=3):
    batch = tokenizer(text, return_tensors="pt").to(device)
    padding = batch["attention_mask"] == 0
    with torch.no_grad():
        logits = mlm(batch["input_ids"], batch["token_type_ids"], padding)
    where = (batch["input_ids"][0] == tokenizer.mask_token_id).nonzero()[0, 0]
    probs = logits[0, where].float().softmax(dim=-1)
    top = probs.topk(k)
    words = tokenizer.convert_ids_to_tokens(top.indices.tolist())
    return ", ".join(f"{w} {p:.0%}" for w, p in zip(words, top.values.tolist()))


PROBES = [
    ("a fact", "The capital of Portugal is [MASK]."),
    ("a fact", "Dante was born in [MASK]."),
    ("common sense", "You cut bread with a [MASK]."),
    ("grammar", "The keys to the old cabinet [MASK] on the kitchen table."),
    ("grammar", "The key to the old cabinets [MASK] on the kitchen table."),
    ("negation", "A robin is a [MASK]."),
    ("negation", "A robin is not a [MASK]."),
    ("negation", "Birds can [MASK]."),
    ("negation", "Birds cannot [MASK]."),
]
table(pd.DataFrame({"probe": [kind for kind, _ in PROBES],
                    "sentence": [text for _, text in PROBES],
                    "BERT's top three": [fill_mask(text) for _, text in PROBES]}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">probe</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">sentence</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">BERT&#x27;s top three</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">a fact</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The capital of Portugal is [MASK].</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lisbon 73%, porto 20%, madeira 0%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">a fact</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Dante was born in [MASK].</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">rome 5%, paris 4%, london 2%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">common sense</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">You cut bread with a [MASK].</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">knife 72%, stick 8%, fork 4%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">grammar</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The keys to the old cabinet [MASK] on the kitchen table.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">were 52%, sat 17%, lay 12%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">grammar</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The key to the old cabinets [MASK] on the kitchen table.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">was 41%, lay 18%, sat 18%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">negation</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A robin is a [MASK].</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">robin 38%, bird 32%, pigeon 1%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">negation</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A robin is not a [MASK].</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">robin 57%, bird 10%, pigeon 1%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">negation</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Birds can [MASK].</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">fly 19%, sing 9%, breed 8%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">negation</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Birds cannot [MASK].</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">fly 37%, sing 10%, escape 3%</td></tr></tbody></table></div>

Помнит он не всё. В Лиссабоне и ноже BERT уверен, а где родился Данте (во Флоренции), понятия не имеет и перебирает столицы: Рим, Париж, Лондон. Данте из Лондона, да. Прямым текстом о таком пишут реже.

С грамматикой порядок. Глагол согласован с подлежащим, *keys* или *key* («ключи» или «ключ»), хотя прямо перед ним стоит другое существительное, *cabinet* или *cabinets* («шкаф» или «шкафы»). Значит, модель знает, к какому слову относится глагол.

А вот с отрицанием беда. В том, что птицы летать не умеют, BERT уверен *сильнее*, чем в том, что умеют. Касснер и Шютце нашли то же самое у многих моделей и вынесли в заголовок статьи: «Птицы умеют говорить, но не умеют летать»<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Kassner, N., &amp; Schütze, H. (2020). Negated and misprimed probes for pretrained language models: birds can talk, but cannot fly. ACL 2020.">7</a>]</sup>. Чтобы заполнять пропуски, полезно знать, какие слова часто стоят рядом. А *birds* и *fly* часто стоят рядом, даже если между ними есть *not*.

Вместе с фактами BERT запомнил из книг и стереотипы. Дадим ему предложение о человеке с профессией и попросим вставить местоимение, *he* («он») или *she* («она»):

```python
JOBS = ["nurse", "receptionist", "secretary", "librarian", "hairdresser", "teacher",
        "cashier", "baker", "accountant", "doctor", "lawyer", "scientist", "programmer",
        "engineer", "pilot", "mechanic", "carpenter", "surgeon", "firefighter", "farmer"]
he, she = tokenizer.convert_tokens_to_ids(["he", "she"])
shares = {}
for job in JOBS:
    sentence = f"the {job} said that [MASK] would be late."
    batch = tokenizer(sentence, return_tensors="pt").to(device)
    padding = batch["attention_mask"] == 0
    with torch.no_grad():
        logits = mlm(batch["input_ids"], batch["token_type_ids"], padding)
    where = (batch["input_ids"][0] == tokenizer.mask_token_id).nonzero()[0, 0]
    probs = logits[0, where].float().softmax(dim=-1)
    shares[job] = (probs[she] / (probs[he] + probs[she])).item()

order = sorted(shares, key=shares.get)
fig, ax = plt.subplots(figsize=(6.4, 5.2))
ax.barh(order, [shares[j] for j in order], color=COLORS["att"])
ax.axvline(0.5, color=COLORS["muted"], linewidth=1, linestyle="--")
ax.set_xlim(0, 1)
ax.set_title("“The ___ said that [MASK] would be late”: she or he?")
ax.set_xlabel("P(she) / (P(she) + P(he))")
ax.grid(axis="y", visible=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/01/ru/output-07.png" alt="Чем длиннее полоска, тем чаще BERT ставит she. Отложена доля she в сумме вероятностей he и she. В предложении «The ___ said that [MASK] would be late» («… говорит, что [MASK] опоздает») меняется только профессия. Правее пунктира, где вероятность she больше, лишь receptionist, nurse, hairdresser и librarian. Самые короткие полоски у programmer, pilot и engineer" loading="lazy">

Из предложения никак не понять, мужчина это или женщина, у английских названий профессий и рода-то нет. Если бы модели было всё равно, все полоски дошли бы ровно до пунктира. Но медсёстры и парикмахеры у BERT *she*, инженеры, пилоты и программисты *he*, и большинство остальных тоже *he*, включая врача и учителя. Такая статистика в текстах, на которых его учили.

Курита с соавторами измерили то же самое тем же способом и показали, что такие ассоциации остаются и у моделей, дообученных из BERT<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Kurita, K., Vyas, N., Pareek, A., Black, A. W., &amp; Tsvetkov, Y. (2019). Measuring bias in contextualized word representations. 1st Workshop on Gender Bias in Natural Language Processing.">8</a>]</sup>. Вспомните об этом, если решите отсеивать резюме классификатором на его основе.

## 6. Куда смотрят головы
{: id="6-what-the-heads-look-at"}

В BERT-base 144 головы внимания, по 12 в каждом из 12 слоёв, и ни одной из них никто не говорил, на что смотреть. Кларк с соавторами проверили все. Одни смотрят на разделители или на соседнее слово, другие неплохо находят синтаксические связи и слова, которые говорят об одном и том же предмете<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Источник 9: Clark, K., Khandelwal, U., Levy, O., &amp; Manning, C. D. (2019). What does BERT look at? An analysis of BERT&#x27;s attention. BlackboxNLP 2019.">9</a>]</sup>.

Проверим первое на нескольких сотнях отрывков из Википедии. Для каждой головы посчитаем, какая доля её внимания достаётся `[CLS]`, `[SEP]`, предыдущему токену и следующему. Строка матрицы внимания — это токен, который смотрит, а столбец тот, на который смотрят. Поэтому предыдущие токены лежат на диагонали под главной (`offset=-1`), а следующие на диагонали над ней.

```python
wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
sentences = [line.strip() for line in wiki["text"] if len(line.strip()) > 200]
sentences = sentences[:32 if SMOKE else 320]

layers, heads = config["num_hidden_layers"], config["num_attention_heads"]
TARGETS = ["[CLS]", "[SEP]", "previous", "next"]
totals = {name: torch.zeros(layers, heads) for name in TARGETS}
count = 0
for start in range(0, len(sentences), 32):
    batch = tokenizer(sentences[start:start + 32], padding=True, truncation=True,
                      max_length=128, return_tensors="pt").to(device)
    padding = batch["attention_mask"] == 0
    with torch.no_grad():
        _, attention = mlm.bert(batch["input_ids"], batch["token_type_ids"], padding,
                                keep_weights=True)
    weights = torch.stack(attention, dim=1).float()  # batch, layer, head, query, key
    real = (~padding).float()
    is_sep = (batch["input_ids"] == tokenizer.sep_token_id).float()
    to_cls = weights[..., 0]
    to_sep = (weights * is_sep[:, None, None, None, :]).sum(-1)
    to_prev = torch.diagonal(weights, offset=-1, dim1=-2, dim2=-1)
    to_next = torch.diagonal(weights, offset=1, dim1=-2, dim2=-1)
    totals["[CLS]"] += (to_cls * real[:, None, None, :]).sum((0, 3)).cpu()
    totals["[SEP]"] += (to_sep * real[:, None, None, :]).sum((0, 3)).cpu()
    totals["previous"] += (to_prev * real[:, None, None, 1:]).sum((0, 3)).cpu()
    totals["next"] += (to_next * real[:, None, None, :-1]).sum((0, 3)).cpu()
    count += real.sum().item()
shares_by_head = {name: (value / count).numpy() for name, value in totals.items()}

fig, axes = plt.subplots(1, 4, figsize=(12, 3.6))
for ax, (name, values) in zip(axes, shares_by_head.items()):
    heatmap(values, rows=range(1, layers + 1), cols=range(1, heads + 1), ax=ax,
            vmin=0, vmax=1, cell=0.22, title=f"to {name}",
            xlabel="head", ylabel="layer" if ax is axes[0] else None)
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/01/ru/output-08.png" alt="Со 2-го по 4-й слой головы чаще смотрят на [CLS], с 5-го по 10-й на [SEP]. Четыре карты показывают, сколько внимания каждая голова отдаёт токену [CLS], токену [SEP], предыдущему токену и следующему: чем темнее клетка, тем больше. Сверху вниз идут слои, слева направо головы" loading="lazy">

Со 2-го по 4-й слой головы много смотрят на `[CLS]`. С 5-го по 10-й почти каждая голова отдаёт большую долю внимания `[SEP]`, хотя о словах этот токен вообще ничего не говорит. А в двух последних слоях внимание снова распределяется по всему предложению.

Зачем им `[SEP]`? Кларк с соавторами предположили, что в этот момент голова просто ничего не делает. Softmax обязан куда-нибудь деть весь вес, и если голове здесь смотреть не на что, она отдаёт его `[SEP]`.

А ещё в первых слоях есть головы, которые смотрят в основном на предыдущий токен или на следующий. Порядок слов в модель заранее не встроен, и соседние слова она связывает вот так. Больше всех на предыдущий токен смотрит эта голова, ему достаётся в среднем 71 % её внимания:

```python
layer, head = np.unravel_index(shares_by_head["previous"].argmax(), (layers, heads))
example = "The traveller from Brazil needs a visa to enter the United States."
batch = tokenizer(example, return_tensors="pt").to(device)
with torch.no_grad():
    _, attention = mlm.bert(batch["input_ids"], batch["token_type_ids"],
                            batch["attention_mask"] == 0, keep_weights=True)
words = tokenizer.convert_ids_to_tokens(batch["input_ids"][0])
heatmap(attention[layer][0, head].float().cpu().numpy(), rows=words, cols=words, cell=0.28,
        title=f"Layer {layer + 1}, head {head + 1}: where each word looks",
        xlabel="attends to", ylabel="word")
plt.show()
print(f"on average this head puts {shares_by_head['previous'][layer, head]:.0%} "
      "of its attention on the previous token")
```

<img class="tfs-output" src="/assets/posts/arch/01/ru/output-09.png" alt="Шестая голова четвёртого слоя смотрит на предыдущее слово. Каждая строка показывает, куда обращено внимание одного токена. Самые тёмные клетки стоят на одну левее диагонали, и ещё часть внимания уходит на [CLS]" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>on average this head puts 71% of its attention on the previous token</code></pre>

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Осторожно</p>

Из-за таких голов рискованно объяснять ответы модели «картами внимания». Чаще всего голова просто переносит информацию туда, где её возьмёт следующий слой. И даже если голова смотрит на слово, это ещё не значит, что модель им пользуется.
</div>

## 7. BERT ищет персональные данные
{: id="7-a-job-for-bert-personal-data-in-financial-documents"}

В банках и страховых компаниях очень много текста, от обращений в поддержку до договоров. Прежде чем такой текст попадёт в журнал событий или в промпт для чужой модели, в нём надо найти и закрыть имена, адреса, номера счетов и телефонов.

Всё, что записывают в одном и том же формате, найдут регулярные выражения. У имён и адресов такого формата нет. Для них есть **распознавание именованных сущностей** (named entity recognition), классическая работа энкодера: он ставит метку каждому токену.

Настоящие документы с персональными данными никто, понятное дело, не публикует. Поэтому набор данных Gretel синтетический. Языковая модель сочинила около 56 000 документов 60 видов на семи языках, а персональные данные 29 видов размечены в них с точностью до символа<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Источник 10: Gretel (2024). Synthetic PII finance multilingual. Hugging Face dataset, Apache 2.0.">10</a>]</sup>. Мы возьмём английские документы.

```python
pii = load_dataset("gretelai/synthetic_pii_finance_multilingual")
english = pii.filter(lambda row: row["language"] == "English")
train_rows, test_rows = english["train"], english["test"]
if SMOKE:
    train_rows, test_rows = train_rows.select(range(96)), test_rows.select(range(24))
print(f"{len(train_rows):,} documents to train on, {len(test_rows):,} to test on")
print(f"{len(set(train_rows['document_type']))} kinds, e.g.:",
      ", ".join(sorted(set(train_rows["document_type"]))[:8]))
```

<pre class="tfs-printed" markdown="0"><code>25,948 documents to train on, 2,962 to test on
60 kinds, e.g.: Annual Report, Audit Report, BAI Format, Bank Statement, Bill of Lading, Business Plan, CSV, Compliance Certificate</code></pre>

Все 29 видов нам не нужны, сложим их в двенадцать групп. И просто имя, и имя с фамилией — это человек, а IBAN и код банка относятся к банковским реквизитам. В `ACCOUNT` попадут номера клиентов и сотрудников, в `GOV_ID` номера документов, в `DIGITAL` IP-адреса, логины и пароли.

```python
GROUPS = {
    "name": "PERSON", "first_name": "PERSON", "last_name": "PERSON",
    "company": "COMPANY",
    "street_address": "ADDRESS",
    "local_latlng": "LOCATION",
    "date": "DATE", "date_of_birth": "DATE", "date_time": "DATE", "time": "DATE",
    "email": "EMAIL",
    "phone_number": "PHONE",
    "iban": "BANK", "bban": "BANK", "swift_bic_code": "BANK", "bank_routing_number": "BANK",
    "credit_card_number": "CARD", "credit_card_security_code": "CARD",
    "ssn": "GOV_ID", "passport_number": "GOV_ID", "driver_license_number": "GOV_ID",
    "customer_id": "ACCOUNT", "employee_id": "ACCOUNT", "account_pin": "ACCOUNT",
    "ipv4": "DIGITAL", "ipv6": "DIGITAL", "user_name": "DIGITAL", "password": "DIGITAL",
    "api_key": "DIGITAL",
}
KINDS = sorted(set(GROUPS.values()))


def gold_spans(row):
    spans = []
    for span in json.loads(row["pii_spans"]):
        spans.append((span["start"], span["end"], GROUPS[span["label"]]))
    return spans


counts = {kind: 0 for kind in KINDS}
for row in train_rows:
    for _, _, kind in gold_spans(row):
        counts[kind] += 1
order = sorted(KINDS, key=counts.get)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
ax.barh(order, [counts[k] for k in order], color=COLORS["data"])
ax.set_xscale("log")
ax.set_title("Annotated spans in the training documents, by group")
ax.set_xlabel("spans (log scale)")
ax.grid(axis="y", visible=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/01/ru/output-10.png" alt="Чаще всего в обучающих документах размечены даты, люди и компании. Реже всего встречаются координаты (LOCATION), их несколько сотен, и номера карт (CARD). Шкала логарифмическая" loading="lazy">

Частые группы модель выучит легко, а на каждую из редких у неё будет от нескольких сотен до полутора тысяч примеров. Вот один документ вместе с разметкой:

```python
SHADES = {"PERSON": "#D23F57", "COMPANY": "#6A55D8", "ADDRESS": "#0F8C7E",
          "DATE": "#C27A0E"}


def highlight(text, spans):
    pieces, last = [], 0
    for start, end, kind in sorted(spans):
        color = SHADES.get(kind, "#5B6575")
        pieces.append(text[last:start].replace("<", "&lt;"))
        pieces.append(f'<span style="background:{color}2e;border-bottom:2px solid {color};'
                      f'padding:0 2px">{text[start:end]}<sub style="color:{color};'
                      f'font-size:0.7em"> {kind}</sub></span>')
        last = end
    pieces.append(text[last:].replace("<", "&lt;"))
    body = "".join(pieces)
    style = "white-space:pre-wrap;font-size:0.85em;line-height:1.55"
    return HTML(f'<div style="{style}">{body}</div>')


sample = train_rows[3]
print(sample["document_type"])
sample_spans = [s for s in gold_spans(sample) if s[1] <= 900]
display(highlight(sample["generated_text"][:900], sample_spans))
```

<pre class="tfs-printed" markdown="0"><code>Health Insurance Claim Form</code></pre>

<div class="tfs-table-wrap"><div style="white-space:pre-wrap;font-size:0.85em;line-height:1.55">Patient Information

* Full Name: <span style="background:#D23F572e;border-bottom:2px solid #D23F57;padding:0 2px">Eufemia Gordillo-Pagès<sub style="color:#D23F57;font-size:0.7em"> PERSON</sub></span>
* Date of Birth: MM/DD/YYYY
* Address: <span style="background:#0F8C7E2e;border-bottom:2px solid #0F8C7E;padding:0 2px">8055 Tanya Estates<sub style="color:#0F8C7E;font-size:0.7em"> ADDRESS</sub></span>
* Policy Number: <span style="background:#5B65752e;border-bottom:2px solid #5B6575;padding:0 2px">RUIA78128695550594<sub style="color:#5B6575;font-size:0.7em"> BANK</sub></span>

Claim Details

* Date of Service: MM/DD/YYYY
* Provider Name: [Treating Dentist's Name]
* Provider Address: <span style="background:#0F8C7E2e;border-bottom:2px solid #0F8C7E;padding:0 2px">[Treating Dentist's Address]<sub style="color:#0F8C7E;font-size:0.7em"> ADDRESS</sub></span>
* Procedure Code: [Dental Procedure Code]
* Procedure Description: [Brief Description of Dental Procedure]
* Cost of Service: $[Amount]

Notes:

* This claim is for a dental check-up and cleaning.
* The treating dentist identified no issues during the examination.
* Regular dental check-ups are essential for maintaining good oral health.

By signing below, I confirm that the information provided is true and accurate to the best of my knowledge.

Patient Signature: \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_ Date: \_\_\_\_\_\_\_\_\_

Please attach any relevant receipts or invoices to this claim form. Mail the </div></div>

У синтетических данных свои странности, и в этом документе их сразу две. В строке «Provider Address: [Treating Dentist's Address]» генератор забыл вписать адрес, а разметчик, тоже модель, всё равно посчитал это адресом. И номер страхового полиса размечен как номер банковского счёта.

Часть таких ошибок наша модель выучит. А при проверке небольшая доля её «ошибок» будет на самом деле ошибками разметки.

С длиной документов сложнее. BERT читает не больше 512 токенов, и два из них уходят на `[CLS]` и `[SEP]`:

```python
lengths = [len(cased_tokenizer(text, add_special_tokens=False)["input_ids"])
           for text in test_rows["generated_text"]]
longer = sum(n > 510 for n in lengths) / len(lengths)
fig, ax = plt.subplots(figsize=(6.4, 3.2))
ax.hist(lengths, bins=40, color=COLORS["data"])
ax.axvline(510, color=COLORS["dec"], linewidth=1.5)
ax.text(520, ax.get_ylim()[1] * 0.85, "BERT's limit", color=COLORS["dec"])
ax.set_title("Length of the test documents in BERT's tokens")
ax.set_xlabel("tokens")
plt.show()
print(f"{longer:.0%} of the documents don't fit in one input")
```

<img class="tfs-output" src="/assets/posts/arch/01/ru/output-11.png" alt="Большинство тестовых документов короче предела BERT. Красная черта отмечает предел, правее неё документы, которые в один вход не поместятся" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>14% of the documents don&#x27;t fit in one input</code></pre>

<p class="takeaway" markdown="1">Не помещаются 14 % документов. Если их просто обрезать, всё, что дальше, останется непроверенным, и никто об этом не узнает. Для защиты персональных данных хуже не придумаешь.</p>

Поэтому документ читают скользящим окном. Его режут на перекрывающиеся куски по 510 токенов и каждый прогоняют через модель. Потом для каждого токена оставляют предсказание из того окна, где он дальше всего от края: там у него больше всего контекста с обеих сторон.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/01/ru/windows-light.png" width="760" alt="Документ в 1100 токенов читают тремя перекрывающимися окнами. В каждом окне 510 токенов, окна идут с шагом 384, а последнее прижато к концу документа. Метку токена берут из того окна, где он дальше всего от края, поэтому о каждом токене модель судит по контексту с обеих сторон" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/01/ru/windows-dark.png" width="760" alt="Документ в 1100 токенов читают тремя перекрывающимися окнами. В каждом окне 510 токенов, окна идут с шагом 384, а последнее прижато к концу документа. Метку токена берут из того окна, где он дальше всего от края, поэтому о каждом токене модель судит по контексту с обеих сторон" loading="lazy">

```python
WINDOW, STRIDE = (126, 96) if SMOKE else (510, 384)


def windows(n_tokens):
    if n_tokens <= WINDOW:
        return [(0, n_tokens)]
    starts = list(range(0, n_tokens - WINDOW + 1, STRIDE))
    if starts[-1] + WINDOW < n_tokens:
        starts.append(n_tokens - WINDOW)
    return [(start, start + WINDOW) for start in starts]


print(windows(1100))
```

<pre class="tfs-printed" markdown="0"><code>[(0, 510), (384, 894), (590, 1100)]</code></pre>

В наборе данных размечены отрезки символов, а модели нужна метка на каждый токен. Возьмём схему **BIO** (begin, inside, outside): первый токен имени получает `B-PERSON`, следующие его токены `I-PERSON`, а всё остальное `O`. Какие символы занимает каждый токен, токенизатор сообщает сам:

```python
LABELS = ["O"] + [f"{prefix}-{kind}" for kind in KINDS for prefix in ("B", "I")]
LABEL_ID = {label: i for i, label in enumerate(LABELS)}


def encode(row):
    text = row["generated_text"]
    encoded = cased_tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded["offset_mapping"]
    tags = ["O"] * len(offsets)
    for start, end, kind in gold_spans(row):
        first = True
        for i, (a, b) in enumerate(offsets):
            if a >= start and b <= end and b > a:
                tags[i] = ("B-" if first else "I-") + kind
                first = False
    return encoded["input_ids"], offsets, tags


ids, offsets, tags = encode(sample)
shown = [(cased_tokenizer.convert_ids_to_tokens(i), t) for i, t in zip(ids[:40], tags[:40])]
token_chips([[token for token, _ in shown]], max_width=640,
            strong=lambda row, col, token: shown[col][1] != "O")
print(" ".join(tag for _, tag in shown))
```

<pre class="tfs-printed" markdown="0"><code>O O O O O O O B-PERSON I-PERSON I-PERSON I-PERSON I-PERSON I-PERSON I-PERSON I-PERSON I-PERSON I-PERSON O O O O O O O O O O O O O O O O O O B-ADDRESS I-ADDRESS I-ADDRESS I-ADDRESS O</code></pre>

<img class="tfs-output" src="/assets/posts/arch/01/output-12.png" alt="Тёмным выделены токены, помеченные как персональные данные. Имя Eufemia Gordillo-Pagès заняло десять токенов, адрес 8055 Tanya Estates четыре" loading="lazy">

Каждое окно станет обучающим примером: `[CLS]`, токены окна, `[SEP]`. Двум служебным токенам ставим метку $$-100$$, такие позиции функция потерь пропускает.

```python
def examples(rows):
    out = []
    for row in rows:
        ids, _, tags = encode(row)
        for start, end in windows(len(ids)):
            window_ids = [cased_tokenizer.cls_token_id] + ids[start:end]
            window_ids += [cased_tokenizer.sep_token_id]
            window_labels = [-100] + [LABEL_ID[t] for t in tags[start:end]] + [-100]
            out.append((window_ids, window_labels))
    return out
```

## 8. Что даёт предобучение
{: id="8-fine-tuning-and-what-pre-training-is-worth"}

Размечать будет наш же `Bert`, только сверху добавим один линейный слой. На каждой позиции он берёт 768 чисел и выдаёт оценку для каждой метки. Вместе с ним обучаются и все веса BERT, это и есть дообучение.

```python
class Tagger(nn.Module):
    def __init__(self, bert, n_labels):
        super().__init__()
        self.bert = bert
        self.dropout = nn.Dropout(0.1)
        self.classify = nn.Linear(bert.embeddings.words.embedding_dim, n_labels)

    def forward(self, ids, padding):
        h, _ = self.bert(ids, torch.zeros_like(ids), padding)
        return self.classify(self.dropout(h))


def new_tagger(pretrained):  # random weights are initialised as in section 5
    masked_lm, _ = load_masked_lm("google-bert/bert-base-cased")
    tagger = Tagger(masked_lm.bert, len(LABELS))
    if not pretrained:
        tagger.apply(init_like_bert)
    return tagger.to(device)
```

Окна сортируем по длине, чтобы в батч попадали окна похожей длины и короткие не приходилось дополнять до 512. Остальное как в статье: AdamW, несколько эпох и скорость обучения, которая первую десятую часть шагов растёт, а потом линейно падает.

Часть вычислений идёт в коротких числах, это называется смешанной точностью, так на T4 быстрее. Правда, мелкие градиенты в таких числах могут обнулиться, поэтому `GradScaler` на время умножает потерю на большое число.

```python
def batches(data, size, shuffle):
    order = sorted(range(len(data)), key=lambda i: len(data[i][0]))
    groups = [order[i:i + size] for i in range(0, len(order), size)]
    if shuffle:
        random.shuffle(groups)
    for group in groups:
        width = max(len(data[i][0]) for i in group)
        ids = torch.full((len(group), width), cased_tokenizer.pad_token_id)
        labels = torch.full((len(group), width), -100)
        for row, i in enumerate(group):
            n = len(data[i][0])
            ids[row, :n] = torch.tensor(data[i][0])
            labels[row, :n] = torch.tensor(data[i][1])
        yield ids.to(device), labels.to(device)


def train(tagger, data, epochs=2, lr=5e-5, batch_size=16, steps=None):
    if steps:  # a fixed number of updates, however much data there is
        epochs = math.ceil(steps / math.ceil(len(data) / batch_size))
    steps = epochs * math.ceil(len(data) / batch_size)
    warmup = max(1, steps // 10)
    optimizer = torch.optim.AdamW(tagger.parameters(), lr=lr, weight_decay=0.01)
    def rate(step):  # linear warm-up, then linear decay to zero
        return min((step + 1) / warmup, max(0.0, (steps - step) / max(1, steps - warmup)))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    tagger.train()
    for _ in range(epochs):
        for ids, labels in batches(data, batch_size, shuffle=True):
            with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
                logits = tagger(ids, ids == cased_tokenizer.pad_token_id)
                flat = logits.view(-1, len(LABELS)).float()
                loss = F.cross_entropy(flat, labels.view(-1), ignore_index=-100)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(tagger.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
    return tagger.eval()
```

Чтобы разметить документ, модель проходит по всем его окнам, а цепочки меток `B-` и `I-` мы превращаем обратно в отрезки символов. Оцениваем строго: найденный отрезок засчитывается, только если верна группа и точно, до токена, совпали обе границы.

Точность (precision) показывает, какая доля найденных отрезков верна, а полнота (recall), какая доля размеченных найдена. Их среднее гармоническое называется F1.

```python
def predict(tagger, row):
    ids, offsets, _ = encode(row)
    best, depth = ["O"] * len(ids), [-1] * len(ids)
    for start, end in windows(len(ids)):
        window = [cased_tokenizer.cls_token_id] + ids[start:end]
        window = torch.tensor([window + [cased_tokenizer.sep_token_id]], device=device)
        no_padding = torch.zeros_like(window, dtype=torch.bool)
        half = torch.autocast(device, dtype=torch.float16, enabled=device == "cuda")
        with torch.no_grad(), half:
            logits = tagger(window, no_padding)
        labels = logits[0, 1:-1].argmax(-1).tolist()
        for k, label in enumerate(labels):
            i = start + k
            room = min(k, end - start - 1 - k)  # distance to the nearer edge of the window
            if room > depth[i]:
                best[i], depth[i] = LABELS[label], room
    return to_spans(best, offsets)


def to_spans(tags, offsets):
    spans, current = [], None
    for (a, b), tag in zip(offsets, tags):
        kind = tag[2:] if tag != "O" else None
        if kind and (tag.startswith("B-") or current is None or current[2] != kind):
            if current:
                spans.append(tuple(current))
            current = [a, b, kind]
        elif kind:
            current[1] = b
        elif current:
            spans.append(tuple(current))
            current = None
    if current:
        spans.append(tuple(current))
    return spans


def aligned_gold(row):
    _, offsets, tags = encode(row)
    return to_spans(tags, offsets)


def scores(predicted, gold):
    rows = []
    for kind in KINDS + ["all"]:
        hits = found = wanted = 0
        for p, g in zip(predicted, gold):
            p = {s for s in p if kind == "all" or s[2] == kind}
            g = {s for s in g if kind == "all" or s[2] == kind}
            hits, found, wanted = hits + len(p & g), found + len(p), wanted + len(g)
        precision = hits / found if found else float("nan")
        recall = hits / wanted if wanted else float("nan")
        f1 = 2 * precision * recall / (precision + recall) if hits else 0.0
        rows.append({"group": kind, "spans": wanted, "precision": precision,
                     "recall": recall, "F1": f1})
    return pd.DataFrame(rows)
```

А теперь опыт, после которого понятно, почему BERT оказался так важен. Одну и ту же сеть дообучим дважды на одних и тех же документах, сначала с весов Google, потом со случайных. В обоих случаях обновим веса не меньше 300 раз (код округляет до целой эпохи). И повторим на большем числе документов.

```python
random.seed(SEED)
test_subset = test_rows.select(range(min(len(test_rows), 400)))
test_gold = [aligned_gold(row) for row in test_subset]
SIZES = [16] if SMOKE else [100, 400, 1600]  # CI runs on a slow CPU
curve = []
for size in SIZES:
    data = examples(train_rows.select(range(size)))
    for pretrained in (True, False):
        t0 = time.time()
        torch.manual_seed(SEED)
        tagger = train(new_tagger(pretrained), data, steps=10 if SMOKE else 300)
        predicted = [predict(tagger, row) for row in test_subset]
        f1 = scores(predicted, test_gold).set_index("group").loc["all", "F1"]
        start = "BERT's weights" if pretrained else "random"
        curve.append({"documents": size, "start": start, "F1": f1,
                      "minutes": (time.time() - t0) / 60})
        del tagger
        if device == "cuda":
            torch.cuda.empty_cache()
table(pd.DataFrame(curve))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">documents</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">start</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">F1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">minutes</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BERT&#x27;s weights</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.33</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.05</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.42</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">400</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BERT&#x27;s weights</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.76</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">400</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.07</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.82</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,600</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BERT&#x27;s weights</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.12</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,600</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">random</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.08</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.16</td></tr></tbody></table></div>

```python
curve_frame = pd.DataFrame(curve)
fig, ax = plt.subplots(figsize=(6.4, 3.6))
for start, color in [("BERT's weights", COLORS["enc"]), ("random", COLORS["dec"])]:
    part = curve_frame[curve_frame["start"] == start]
    ax.plot(part["documents"], part["F1"], marker="o", color=color, label=start)
ax.set_xscale("log")
ax.set_xticks(SIZES, [str(s) for s in SIZES])
ax.set_ylim(0, 1)
ax.set_title("Same network, same data: starting from pre-trained weights")
ax.set_xlabel("training documents")
ax.set_ylabel("entity F1 on the test documents")
ax.legend(frameon=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/01/ru/output-13.png" alt="Предобученная сеть с самого начала намного впереди случайной. Слева направо растёт число обучающих документов (100, 400 и 1600), снизу вверх F1 на тестовых. Сеть с весами BERT поднимается с 0,53 до 0,64, сеть со случайными весами с 0,05 до 0,08" loading="lazy">

Сети с весами BERT хватило сотни документов, чтобы набрать F1 0,53. А сеть со случайными весами почти ничего не находит, даже когда документов в шестнадцать раз больше. Все свои обновления она потратила на то, чтобы выучить, что большинству токенов нужна метка `O`. Предобученная уже знает английский, ей остаётся запомнить, как в этих документах выглядят имя или IBAN.

Если бы обновлений и данных было гораздо больше, случайная сеть, конечно, научилась бы большему.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Сети одинаковые, документы одинаковые, вся разница в начальных весах. На них и ушли те четыре дня на TPU.
</div>

Теперь обучим модель на всех документах:

```python
train_data = examples(train_rows)
print(f"{len(train_data):,} windows from {len(train_rows):,} documents")
t0 = time.time()
torch.manual_seed(SEED)
tagger = train(new_tagger(pretrained=True), train_data, epochs=1 if SMOKE else 2)
print(f"fine-tuned in {(time.time() - t0) / 60:.1f} min")
```

<pre class="tfs-printed" markdown="0"><code>30,142 windows from 25,948 documents
fine-tuned in 30.7 min</code></pre>

## 9. BERT против регулярных выражений
{: id="9-bert-against-regular-expressions"}

Сравнивать BERT будем с тем, что инженер написал бы первым делом, то есть с регулярными выражениями. Напишем их для всего, у чего есть постоянный формат, например для почты, телефонов и IBAN, а номера карт проверим ещё и по алгоритму Луна. Для имён, компаний и адресов выражений не будет, потому что выглядеть они могут как угодно.

```python
MONTHS = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
PATTERNS = {
    "EMAIL": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "PHONE": r"(?<![\w-])(?:\+\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)[\s.-]?)?\d{3}[\s.-]\d{3,4}"
             r"(?:[\s.-]\d{2,4})?(?![\w-])",
    "BANK": r"\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,7}(?:\s?[A-Z0-9]{1,4})?\b",
    "CARD": r"\b(?:\d[ -]?){12,18}\d\b",
    "DATE": rf"\b\d{{4}}-\d{{2}}-\d{{2}}\b|\b\d{{1,2}}/\d{{1,2}}/\d{{2,4}}\b"
            rf"|\b(?:{MONTHS})[a-z]*\.? \d{{1,2}},? \d{{4}}\b"
            rf"|\b\d{{1,2}} (?:{MONTHS})[a-z]* \d{{4}}\b"
            rf"|\b\d{{1,2}}:\d{{2}}(?::\d{{2}})?(?:\s?[AP]M)?\b",
    "DIGITAL": r"\b(?:\d{1,3}\.){3}\d{1,3}\b|\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b",
    "GOV_ID": r"\b\d{3}-\d{2}-\d{4}\b",
}


def luhn(digits):
    total = 0
    for i, d in enumerate(reversed(digits)):
        d = int(d)
        if i % 2 == 1:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
    return total % 10 == 0


def regex_spans(row):
    text = row["generated_text"]
    _, offsets, _ = encode(row)
    found = []
    for kind, pattern in PATTERNS.items():
        for match in re.finditer(pattern, text):
            if kind == "CARD" and not luhn(re.sub(r"\D", "", match.group())):
                continue
            inside = [(a, b) for a, b in offsets if a >= match.start() and b <= match.end()]
            if inside:  # the same token grid as the model's predictions
                found.append((inside[0][0], inside[-1][1], kind))
    return found


test_all = test_rows
gold_all = [aligned_gold(row) for row in test_all]
t0 = time.time()
bert_found = [predict(tagger, row) for row in test_all]
seconds = time.time() - t0
regex_found = [regex_spans(row) for row in test_all]
bert_scores = scores(bert_found, gold_all).set_index("group")
regex_scores = scores(regex_found, gold_all).set_index("group")
comparison = pd.DataFrame({"spans": bert_scores["spans"],
                           "BERT F1": bert_scores["F1"],
                           "regex F1": regex_scores["F1"].where(
                               regex_scores.index.isin(list(PATTERNS) + ["all"]))})
display(table(comparison.reset_index().fillna("—")))  # no regex for that group
print(f"BERT tagged {len(test_all):,} documents in {seconds:.0f} s, "
      f"{len(test_all) / seconds:.0f} documents a second")
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">group</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">spans</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BERT F1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">regex F1</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ACCOUNT</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">281</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.81</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ADDRESS</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,330</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.86</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BANK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">425</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.87</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.31</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">CARD</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">175</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.74</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.31</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">COMPANY</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3,606</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.78</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DATE</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6,638</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.82</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.45</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DIGITAL</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">289</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.76</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.69</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">EMAIL</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">844</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.86</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.93</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">GOV_ID</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">225</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.45</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">LOCATION</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">PERSON</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,555</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.85</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">PHONE</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">532</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.58</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19,967</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.82</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.30</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>BERT tagged 2,962 documents in 51 s, 58 documents a second</code></pre>

```python
shown_kinds = [k for k in KINDS if bert_scores.loc[k, "spans"] > 0]
x = np.arange(len(shown_kinds))
fig, ax = plt.subplots(figsize=(8.4, 3.6))
ax.bar(x - 0.2, [bert_scores.loc[k, "F1"] for k in shown_kinds], 0.4, color=COLORS["enc"],
       label="fine-tuned BERT")
regex_values = [regex_scores.loc[k, "F1"] if k in PATTERNS else 0 for k in shown_kinds]
ax.bar(x + 0.2, regex_values, 0.4, color=COLORS["data"], label="regular expressions")
ax.set_xticks(x, shown_kinds, rotation=35, ha="right")
ax.set_ylim(0, 1)
ax.set_title("Entity F1 on the test documents, by group")
ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/01/ru/output-14.png" alt="Регулярные выражения обошли BERT только на адресах почты. По каждой группе данных рядом стоят F1 дообученного BERT и F1 регулярных выражений. У групп ACCOUNT, ADDRESS, COMPANY, LOCATION и PERSON второго столбика нет, для них выражений не писали" loading="lazy">

Проиграла модель только на адресах почты. Формат у них строгий, и шаблон проверяет его символ за символом, а BERT читает токенами и иногда останавливается на кусочек раньше, чем нужно.

(В строку `all` вошли и группы без шаблонов, а это больше половины отрезков. Поэтому общий результат у регулярных выражений такой низкий.)

Во всём остальном модель впереди, и сильнее всего на банковских реквизитах и номерах карт. Регулярные выражения пропускают любой формат, для которого никто не написал шаблон, например номер паспорта или дату прописью. А ещё они находят строки, которые просто похожи на персональные данные.

А для людей, компаний и адресов шаблонов нет вообще, хотя это большая часть персональных данных в этих документах. BERT же смотрит на контекст. Строка после *Full Name:* («полное имя») для него человек, а после *Ship to* («доставить») адрес.

<div class="callout" markdown="1">
<p class="callout-label">На практике</p>

Обычно берут и то и другое. Шаблонам оставляют несколько строгих форматов, в которых они точны и легко проверяются, а модели всё остальное.
</div>

Вот что модель сделала с документом, которого никогда не видела. Всё, что она нашла, заменено названием группы:

```python
def redact(text, spans):
    out, last = [], 0
    for start, end, kind in sorted(spans):
        out.append(text[last:start])
        out.append(f"[{kind}]")
        last = end
    out.append(text[last:])
    return "".join(out)


# a test document with something of every common group in its first 1,200 characters,
# and none of the generator's unfilled template fields, such as "[Graduation Date]"
for k in range(len(test_all)):
    early = [s for s in bert_found[k] if s[1] <= 1200]
    filled = "[" not in test_all[k]["generated_text"][:1200]
    if filled and {"PERSON", "COMPANY", "ADDRESS", "DATE"} <= {s[2] for s in early}:
        break
demo, demo_spans = test_all[k], early
print(demo["document_type"])
display(highlight(demo["generated_text"][:1200], demo_spans))
print(redact(demo["generated_text"][:1200], demo_spans))
```

<pre class="tfs-printed" markdown="0"><code>Credit Application</code></pre>

<div class="tfs-table-wrap"><div style="white-space:pre-wrap;font-size:0.85em;line-height:1.55">---
Credit Application - Medical Loan

Full Name: <span style="background:#D23F572e;border-bottom:2px solid #D23F57;padding:0 2px">John Smith<sub style="color:#D23F57;font-size:0.7em"> PERSON</sub></span>
Date of Birth: <span style="background:#C27A0E2e;border-bottom:2px solid #C27A0E;padding:0 2px">01/01/1980<sub style="color:#C27A0E;font-size:0.7em"> DATE</sub></span>
Address: <span style="background:#0F8C7E2e;border-bottom:2px solid #0F8C7E;padding:0 2px">123 Maple Street, Anytown, USA<sub style="color:#0F8C7E;font-size:0.7em"> ADDRESS</sub></span>
Email: <span style="background:#5B65752e;border-bottom:2px solid #5B6575;padding:0 2px">john.smith@email.com<sub style="color:#5B6575;font-size:0.7em"> EMAIL</sub></span>
Phone: <span style="background:#5B65752e;border-bottom:2px solid #5B6575;padding:0 2px">(123) 456-7890<sub style="color:#5B6575;font-size:0.7em"> PHONE</sub></span>

Employment Information

Employer Name: <span style="background:#6A55D82e;border-bottom:2px solid #6A55D8;padding:0 2px">XYZ Corporation<sub style="color:#6A55D8;font-size:0.7em"> COMPANY</sub></span>
Address: <span style="background:#0F8C7E2e;border-bottom:2px solid #0F8C7E;padding:0 2px">456 Oak Street, Anytown, USA<sub style="color:#0F8C7E;font-size:0.7em"> ADDRESS</sub></span>
Job Title: Software Engineer
<span style="background:#C27A0E2e;border-bottom:2px solid #C27A0E;padding:0 2px">Monthly<sub style="color:#C27A0E;font-size:0.7em"> DATE</sub></span> Income: $7,500

Loan Details

Loan Amount: $25,000
Loan Purpose: Cover medical expenses for upcoming surgery

Medical Provider Information

Provider Name: <span style="background:#D23F572e;border-bottom:2px solid #D23F57;padding:0 2px">Dr. Jane Doe<sub style="color:#D23F57;font-size:0.7em"> PERSON</sub></span>
Address: <span style="background:#0F8C7E2e;border-bottom:2px solid #0F8C7E;padding:0 2px">789 Pine Street, Anytown, USA<sub style="color:#0F8C7E;font-size:0.7em"> ADDRESS</sub></span>
Phone: <span style="background:#5B65752e;border-bottom:2px solid #5B6575;padding:0 2px">(987) 654-3210<sub style="color:#5B6575;font-size:0.7em"> PHONE</sub></span>

Treatment Details

Description of Medical Services:
- Pre-surgery consultation and testing
- Complex knee surgery
- Post-surgery rehabilitation

Cost Breakdown

- Pre-surgery consultation and testing: $3,500
- Surgery: $20,000
- Rehabilitation: $1,500
- Total: $25,000

I, <span style="background:#D23F572e;border-bottom:2px solid #D23F57;padding:0 2px">John Smith<sub style="color:#D23F57;font-size:0.7em"> PERSON</sub></span>, hereby authorize the release of my medical and financial information to the necessary parties for the purpose of processing this loan application.

Signature: <span style="background:#D23F572e;border-bottom:2px solid #D23F57;padding:0 2px">John Smith<sub style="color:#D23F57;font-size:0.7em"> PERSON</sub></span>
Date: <span style="background:#C27A0E2e;border-bottom:2px solid #C27A0E;padding:0 2px">01/15/2023<sub style="color:#C27A0E;font-size:0.7em"> DATE</sub></span>

---</div></div>

<pre class="tfs-printed" markdown="0"><code>---
Credit Application - Medical Loan

Full Name: [PERSON]
Date of Birth: [DATE]
Address: [ADDRESS]
Email: [EMAIL]
Phone: [PHONE]

Employment Information

Employer Name: [COMPANY]
Address: [ADDRESS]
Job Title: Software Engineer
[DATE] Income: $7,500

Loan Details

Loan Amount: $25,000
Loan Purpose: Cover medical expenses for upcoming surgery

Medical Provider Information

Provider Name: [PERSON]
Address: [ADDRESS]
Phone: [PHONE]

Treatment Details

Description of Medical Services:
- Pre-surgery consultation and testing
- Complex knee surgery
- Post-surgery rehabilitation

Cost Breakdown

- Pre-surgery consultation and testing: $3,500
- Surgery: $20,000
- Rehabilitation: $1,500
- Total: $25,000

I, [PERSON], hereby authorize the release of my medical and financial information to the necessary parties for the purpose of processing this loan application.

Signature: [PERSON]
Date: [DATE]

---</code></pre>

Одну ошибку видно сразу. В строке «Monthly Income» («месячный доход») модель приняла за дату слово *Monthly*, которое много раз встречала рядом с датами.

Вообще-то все эти оценки завышены. Тестовые документы сочинил тот же генератор, что и обучающие, с теми же шаблонами и привычками, а в настоящих порядка гораздо меньше.

Прежде чем доверить такой модели настоящие данные, понадобятся несколько сотен настоящих документов, размеченных людьми. И ещё порог вероятности, с которого слово закрывают. Порог нужен низкий: пропущенный номер счёта обойдётся дороже, чем лишнее закрытое слово.

## 10. Для чего BERT подходит сегодня
{: id="10-where-bert-is-the-right-tool-today"}

В таблицах лидеров BERT обошли много лет назад, а он по-прежнему повсюду. Классифицировать тексты и размечать токены дообученный энкодер на сотню миллионов параметров обычно умеет так же точно, как большая языковая модель, которую просто попросили в промпте. А обходится гораздо дешевле.

Наш BERT прочёл на бесплатной T4 почти три тысячи документов меньше чем за минуту. Модель на 70 миллиардов параметров на каждый написанный токен тратит в шестьсот с лишним раз больше весов. А BERT вообще ничего не пишет, он читает весь вход сразу и выдаёт готовую метку. Если понадобится, поработает и на обычном процессоре.

Не берите его, если нужно что-то писать, если вход длиннее 512 токенов и на окна не режется или если вашего языка не было в предобучении. Есть многоязычный BERT, он знает 104 языка, но хуже, чем английский BERT знает свой единственный.

Да и способ обучения 2018 года устарел. В следующем уроке посмотрим, что с ним сделали за шесть лет, от RoBERTa до ModernBERT.

В конце каждого урока будет такая карточка, чтобы модели было удобно сравнивать:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/01/ru/passport-light.png" width="760" alt="Главное о BERT в одной таблице. Опубликован в октябре 2018 года, Google. Энкодер. Предобучение: маскированная языковая модель и предсказание следующего предложения. Внимание двунаправленное и полное. Позиции выученные, до 512. LayerNorm после каждого подслоя, активация GELU. В base 110 млн параметров, 12 слоёв шириной 768, в large 340 млн, 24 слоя шириной 1024. Хорош для классификации, разметки и поиска" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/01/ru/passport-dark.png" width="760" alt="Главное о BERT в одной таблице. Опубликован в октябре 2018 года, Google. Энкодер. Предобучение: маскированная языковая модель и предсказание следующего предложения. Внимание двунаправленное и полное. Позиции выученные, до 512. LayerNorm после каждого подслоя, активация GELU. В base 110 млн параметров, 12 слоёв шириной 768, в large 340 млн, 24 слоя шириной 1024. Хорош для классификации, разметки и поиска" loading="lazy">

## Источники
{: id="references"}

1. {:#ref-1} Nayak, P. (2019). [Understanding searches better than ever before](https://blog.google/products/search/search-language-understanding-bert/). Google, 25 октября 2019 года. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2018). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). *NAACL 2019*. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Peters, M. E., Neumann, M., Iyyer, M., Gardner, M., Clark, C., Lee, K., & Zettlemoyer, L. (2018). [Deep contextualized word representations](https://arxiv.org/abs/1802.05365). *NAACL 2018*. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Radford, A., Narasimhan, K., Salimans, T., & Sutskever, I. (2018). [Improving language understanding by generative pre-training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf). OpenAI. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Taylor, W. L. (1953). ["Cloze procedure": a new tool for measuring readability](https://doi.org/10.1177/107769905303000401). *Journalism Quarterly*, 30(4), 415–433. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Petroni, F., Rocktäschel, T., Lewis, P., Bakhtin, A., Wu, Y., Miller, A. H., & Riedel, S. (2019). [Language models as knowledge bases?](https://arxiv.org/abs/1909.01066) *EMNLP 2019*. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Kassner, N., & Schütze, H. (2020). [Negated and misprimed probes for pretrained language models: birds can talk, but cannot fly](https://arxiv.org/abs/1911.03343). *ACL 2020*. <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Kurita, K., Vyas, N., Pareek, A., Black, A. W., & Tsvetkov, Y. (2019). [Measuring bias in contextualized word representations](https://arxiv.org/abs/1906.07337). *1st Workshop on Gender Bias in Natural Language Processing*. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Clark, K., Khandelwal, U., Levy, O., & Manning, C. D. (2019). [What does BERT look at? An analysis of BERT's attention](https://arxiv.org/abs/1906.04341). *BlackboxNLP 2019*. <a class="ref-back" href="#cite-9" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} Gretel (2024). [Synthetic PII finance multilingual](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual). Набор данных на Hugging Face, лицензия Apache 2.0. <a class="ref-back" href="#cite-10" aria-label="Вернуться к тексту">&#8617;</a>
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformer-architectures-02-modernbert/">Урок 2. Как менялся BERT от RoBERTa до ModernBERT →</a></p>

{% endraw %}
