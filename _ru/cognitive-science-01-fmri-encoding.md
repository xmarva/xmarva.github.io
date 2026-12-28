---
layout: post
lang: ru
permalink: /ru/blog/2026/cognitive-science-01-fmri-encoding/
title: "Как GPT-2 предсказывает активность мозга"
date: 2026-12-23 09:01:00
description: "Человек в томографе слушает рассказы, GPT-2 читает их же, и одно удаётся предсказать по другому. Модель кодирования фМРТ на Python, написанная с нуля"
tags: [cognitive-science, fmri, encoding-models, neuroscience, gpt-2, language, ridge-regression, brain-decoding]
categories: [machine-learning, cognitive-science]
thumbnail: /assets/posts/cog/01/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/cog/01/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Вычислительная когнитивная наука</strong> · урок 1 из 21 · <a href="/teaching/computational-cognitive-science/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/cognitive-science-01-fmri-encoding-models">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/computational-cognitive-science/blob/main/notebooks/colab/c01_fmri_encoding.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/computational-cognitive-science">код на GitHub</a></p>

В мае 2023 года в Техасском университете в Остине показали декодер, который по активности мозга, записанной с помощью фМРТ, восстанавливал рассказ, звучавший у человека в наушниках. Один из участников слышал вот что: «у меня ещё нет прав и я просто выскочила ровно тогда когда было надо».

А вот что написал декодер, у которого не было ничего, кроме записи кровотока в мозге этого человека: «она не готова она ещё даже не начала учиться водить мне пришлось вытолкнуть её из машины»<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Tang, J., LeBel, A., Jain, S., &amp; Huth, A. G. (2023). Semantic reconstruction of continuous language from non-invasive brain recordings. Nature Neuroscience, 26, 858–866.">1</a>]</sup>. В новостях это назвали чтением мыслей.

Телепат из него, впрочем, посредственный: суть он уловил, а слова по большей части растерял. Учился он примерно на шестнадцати часах записей того же самого человека, а с чужим мозгом справлялся едва лучше, чем наугад. Стоило слушателю отвлечься от рассказа и начать перечислять про себя животных, как терялось почти всё.

И всё-таки декодер находил смысл рассказов, которых прежде не встречал, причём находил его в сигнале, который отстаёт от слов на несколько секунд, да и измеряется всего раз в две секунды.

Держалось всё на **модели кодирования** (encoding model). Она идёт в обратную сторону: по словам, которые слышит человек, предсказывает активность его мозга, кубик за маленьким кубиком. Каждый такой кубик называют **вокселем**.

Сами слова предлагала языковая модель. Модель кодирования прикидывала, каким откликом мозг встретил бы каждую догадку, и в живых оставались те, чьё предсказание больше всего походило на настоящую запись.

Такую модель кодирования мы и построим с нуля на открытых записях той же лаборатории. У нас будет один слушатель, около шестнадцати часов рассказов, 81 126 вокселей и активации GPT-2 на каждом слове, которое он услышал.

По дороге вы на собственных числах рассудите четыре спора: какой слой языковой модели больше всего похож на мозг, выигрывает ли модель покрупнее, сколько в «оценке сходства с мозгом» (brain score) приходится на один только ритм речи и многое ли мозг выдаёт о своём хозяине, если записывать его шестнадцать часов.

<aside class="tldr" markdown="1">
<p class="tldr-label">Коротко</p>

Модель кодирования предсказывает отклик фМРТ в каждом вокселе по тому, что человек слышит. Мы подгоним её по шестнадцати часам записей одного слушателя, и средние слои GPT-2 предскажут отклик немалой части коры, занятой рассказом, куда точнее, чем темп речи или классические векторы слов. По этим предсказаниям удастся узнать и то, какие двадцать секунд нового рассказа слышал человек.

Модель в двенадцать раз крупнее прибавит к этому несколько процентов. Лишние часы записей того же мозга дают куда больше.

<div class="stats">
<div class="stat"><span class="stat-value">16,5 ч</span><span class="stat-label">фМРТ одного человека, который слушал 84 рассказа</span></div>
<div class="stat"><span class="stat-value">27 %</span><span class="stat-label">объяснимой дисперсии приходится на один слой GPT-2, если считать по надёжным вокселям, чей ответ повторяется от раза к разу</span></div>
<div class="stat"><span class="stat-value">97 %</span><span class="stat-label">отрывков нового рассказа по 20 секунд удалось опознать по одному прослушиванию, а наугад вышло бы 3,4 %</span></div>
</div>
</aside>

<img class="tfs-figure tfs-light" src="/assets/posts/cog/01/ru/hero-light.png" width="760" alt="Как по словам рассказа предсказывают отклик мозга. Человек в томографе слушает рассказ, и для каждого слова известно, когда оно прозвучало. GPT-2 превращает слово вместе с предыдущими в вектор. Векторы переводят на часы томографа, который делает снимок каждые 2 секунды, и копируют с задержками от 2 до 8 секунд, потому что кровоток отвечает нейронам с опозданием. Для каждого из 81 126 вокселей отдельная гребневая регрессия подбирает веса, которые связывают эти признаки с измеренным откликом, а судят её по тому, насколько точно она предсказывает отклик на рассказ, которого ещё не видела" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/01/ru/hero-dark.png" width="760" alt="Как по словам рассказа предсказывают отклик мозга. Человек в томографе слушает рассказ, и для каждого слова известно, когда оно прозвучало. GPT-2 превращает слово вместе с предыдущими в вектор. Векторы переводят на часы томографа, который делает снимок каждые 2 секунды, и копируют с задержками от 2 до 8 секунд, потому что кровоток отвечает нейронам с опозданием. Для каждого из 81 126 вокселей отдельная гребневая регрессия подбирает веса, которые связывают эти признаки с измеренным откликом, а судят её по тому, насколько точно она предсказывает отклик на рассказ, которого ещё не видела" loading="lazy">

**Что мы сделаем**

1. Скачаем шестнадцать часов фМРТ одного человека, который слушал 84 рассказа, и точное время каждого слова, которое он слышал.
2. По десяти прослушиваниям одного и того же рассказа измерим, какая часть сигнала в каждом вокселе вообще повторяется, и нарисуем это на плоской карте коры.
3. Переведём слова на часы томографа фильтром Ланцоша и сверим его с кодом самой лаборатории.
4. Напишем гребневую регрессию сразу для 81 126 вокселей, со своим штрафом у каждого, и по одному только темпу слов она сама выучит форму гемодинамического отклика.
5. Предскажем отклик мозга по каждому слою GPT-2, по GPT-2 со случайными весами и по классическим векторам слов, а заодно увидим, кто в какой части коры силён.
6. Будем менять контекст, который видит GPT-2, размер модели и число часов в обучающих данных.
7. По одному только отклику мозга узнаем, какие двадцать секунд нового рассказа слышал человек.

**Что понадобится**: видеокарта. В Kaggle её включают в меню *Settings → Accelerator → GPU*, а в Colab в меню *Runtime → Change runtime type → T4 GPU*.

Ноутбук скачает с OpenNeuro около 20 ГБ откликов фМРТ, но читать их будет по одному рассказу, так что памяти хватит примерно 8 ГБ. GPT-2 четырёх размеров и Qwen2.5 загрузим с Hugging Face Hub.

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
import concurrent.futures
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

for package in ["h5py", "nibabel"]:  # both preinstalled on Kaggle; Colab may lack nibabel
    if importlib.util.find_spec(package) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])

import h5py
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import torch
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap
from transformers import AutoModel, AutoTokenizer, GPT2Config, GPT2Model

SMOKE = env.smoke()  # CI runs the lesson on a few stories; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
torch.set_grad_enabled(False)  # nothing in this lesson trains a network
DATA = WORK_DIR / "ds003020"
S3 = "https://s3.amazonaws.com/openneuro.org/ds003020"
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. От слов к мозгу и обратно
{: id="1-encoding-and-decoding-in-fmri"}

Модель кодирования и модель декодирования отвечают на противоположные вопросы. По определению из обзора лаборатории Джека Галланта, воксельные модели кодирования «предсказывают активность отдельных вокселей при разных стимулах, когнитивных условиях и заданиях», а модель декодирования «по активности вокселей предсказывает сенсорную, когнитивную или двигательную информацию»<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Naselaris, T., Kay, K. N., Nishimoto, S., &amp; Gallant, J. L. (2011). Encoding and decoding in fMRI. NeuroImage, 56(2), 400–410.">2</a>]</sup>.

Там же объяснено, почему начинают с кодирования. Из хорошей модели кодирования оптимальный декодер выводится сам, а обратный путь гораздо труднее. Первым знаменитым результатом и стал декодер, сделанный таким способом.

Кендрик Кей с коллегами подогнали модели кодирования зрительной коры по 1750 фотографиям, а потом с их помощью определяли, на какую из 120 новых фотографий смотрит человек.

В томограф легли двое из авторов статьи, и у одного из них верно угадали 92 % фотографий, хотя наугад вышло бы 0,8 %<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Kay, K. N., Naselaris, T., Prenger, R. J., &amp; Gallant, J. L. (2008). Identifying natural images from human brain activity. Nature, 452, 352–355.">3</a>]</sup>.

Декодер Джерри Тана и его коллег проделывает то же самое с языком. Только 120 фотографий перебрать можно, а все возможные предложения не перечислит никто, поэтому слова-кандидаты предлагает языковая модель. Мы построим то, что на этой схеме стоит в верхней строке.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/01/ru/encode-decode-light.png" width="760" alt="Декодер ищет слова, а проверяет их модель кодирования. Вверху кодирование идёт от стимула к мозгу: слова становятся признаками, а выученные веса предсказывают отклик каждого вокселя. Внизу декодирование движется обратно. Семантический декодер Тана и его коллег (2023) ведёт поиск, внутри которого работает модель кодирования: языковая модель предлагает продолжения уже расшифрованного текста, модель кодирования предсказывает, какой отклик мозга вызвало бы каждое из них, и остаются кандидаты, чьё предсказание ближе всего к измеренному отклику" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/01/ru/encode-decode-dark.png" width="760" alt="Декодер ищет слова, а проверяет их модель кодирования. Вверху кодирование идёт от стимула к мозгу: слова становятся признаками, а выученные веса предсказывают отклик каждого вокселя. Внизу декодирование движется обратно. Семантический декодер Тана и его коллег (2023) ведёт поиск, внутри которого работает модель кодирования: языковая модель предлагает продолжения уже расшифрованного текста, модель кодирования предсказывает, какой отклик мозга вызвало бы каждое из них, и остаются кандидаты, чьё предсказание ближе всего к измеренному отклику" loading="lazy">

## 2. Шестнадцать часов в томографе
{: id="2-sixteen-hours-of-stories-heard-in-a-scanner"}

Записи взяты из открытого набора данных, который лаборатория Александра Хута выложила на OpenNeuro под лицензией CC0<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: LeBel, A., Wagner, L., Jain, S., et al. (2023). A natural language fMRI dataset for voxelwise encoding models. Scientific Data, 10, 555. Data: OpenNeuro ds003020, CC0; code: HuthLab/deep-fMRI-dataset, MIT.">4</a>]</sup>. Люди лежали в томографе с полем 3 Тл и слушали автобиографические рассказы из программ *The Moth Radio Hour* и *Modern Love*, от пяти до пятнадцати минут каждый. Больше от них ничего не требовалось.

Восемь человек прослушали по 27 рассказов, это примерно шесть часов на каждого. Трое из них приходили и дальше, всего на пятнадцать сеансов, и одолели 82 рассказа, почти шестнадцать часов. На таком объёме и учили декодер Тана. С тех пор набор вырос до десяти участников.

Мы возьмём одного из этих троих, UTS01. Раз в 2 секунды томограф делал снимок всего его мозга, вокселями с ребром 2,6 мм. В коде и в статьях такой снимок называется volume.

Один рассказ, в наборе он называется `wheretheressmoke`, за время сеансов проиграли десять раз. Он и будет тестовым. Подгонять по нему мы ничего не станем, зато десять его прослушиваний покажут, какая часть сигнала вообще повторяется.

```python
def fetch(url, path, attempts=5):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(attempts):  # S3 drops a connection now and then; try again
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                with open(part, "wb") as f:
                    shutil.copyfileobj(response, f, length=1 << 22)
            part.rename(path)
            return path
        except OSError:
            if attempt == attempts - 1:
                raise
            time.sleep(5 * (attempt + 1))
    return path


respdict_path = fetch(f"{S3}/derivatives/respdict.json", DATA / "respdict.json")
respdict = json.loads(respdict_path.read_text())  # volumes in every scan
TEST = "wheretheressmoke"  # the story heard ten times
stories = sorted(respdict)
if SMOKE:
    stories = ["adollshouse", "againstthewind", "avatar", "buck", "legacy", TEST]
hours = sum(respdict[s] for s in stories) * 2 / 3600  # one volume every 2 seconds
print("stories:", len(stories))
print(f"scanner time with the stories: {hours:.1f} hours")
```

<pre class="tfs-printed" markdown="0"><code>stories: 84
scanner time with the stories: 16.5 hours</code></pre>

К каждому рассказу приложена расшифровка, выровненная по звуку, в формате TextGrid фонетической программы Praat. В ней записаны начало и конец каждого слова и каждой фонемы, и по этой разметке слова и снимки мозга можно поставить на одни часы.

```python
with concurrent.futures.ThreadPoolExecutor(8) as pool:
    grids = {}
    urls = [f"{S3}/derivatives/TextGrids/{s}.TextGrid" for s in stories]
    paths = [DATA / "TextGrids" / f"{s}.TextGrid" for s in stories]
    for story, path in zip(stories, pool.map(fetch, urls, paths)):
        grids[story] = path.read_text(encoding="utf-8", errors="replace")
formats = {}
for text in grids.values():
    first = text.lstrip().split("\n")[0]
    if "chronological" in first:
        kind = "chronological"
    else:
        kind = "long" if "item [" in text else "short"
    formats[kind] = formats.get(kind, 0) + 1
print("transcripts by format:", formats)
```

<pre class="tfs-printed" markdown="0"><code>transcripts by format: {&#x27;long&#x27;: 81, &#x27;chronological&#x27;: 2, &#x27;short&#x27;: 1}</code></pre>

Почти все расшифровки сохранены в длинном текстовом формате Praat, где на каждое число уходит отдельная строка вида `xmin = …`.

Остальные лежат в двух других форматах, которые умеет писать Praat, в коротком и в «хронологическом». Функция, знакомая только с первым, ничего в них не найдёт и промолчит об этом. Наша знает все три. Паузы, вдохи и служебные пометки программы-выравнивателя мы выбрасываем, как выбрасывает их и код лаборатории.

```python
LONG = re.compile(r'xmin = ([\d.]+)\s*\n\s*xmax = ([\d.]+)\s*\n\s*text = "(.*)"')


def chronological(lines):  # "tier start end" on one line, the label on the next
    names = []
    i = 3
    while lines[i].startswith('"IntervalTier"'):
        names.append(lines[i].split('"')[3])
        i += 1
    tiers = {name: [] for name in names}
    while i + 1 < len(lines) and lines[i]:
        number, start, end = lines[i].split()[:3]
        label = lines[i + 1].strip('"')
        tiers[names[int(number) - 1]].append((float(start), float(end), label))
        i += 2
    return tiers


def short(lines):  # bare values: a tier's name, its span and size, then start, end, label
    tiers, i = {}, 0
    while i < len(lines):
        if lines[i] != '"IntervalTier"':
            i += 1
            continue
        name, n = lines[i + 1].strip('"'), int(lines[i + 4])
        i += 5
        tiers[name] = []
        for _ in range(n):
            label = lines[i + 2].strip('"')
            tiers[name].append((float(lines[i]), float(lines[i + 1]), label))
            i += 3
    return tiers


def read_textgrid(text):
    text = text.replace("\r", "")
    lines = [line.strip() for line in text.split("\n")]
    if lines[0].startswith('"Praat chronological'):
        return chronological(lines)
    if "item [" not in text:
        return short(lines)
    tiers = {}  # the long format: "xmin = ", "xmax = ", "text = " for every interval
    for part in text.split('class = "IntervalTier"')[1:]:
        name = re.search(r'name = "(.*)"', part).group(1)
        tiers[name] = [(float(a), float(b), c) for a, b, c in LONG.findall(part)]
    return tiers


# silences, breaths, laughter and the aligner's own markers are not words
SKIP = {"sentence_start", "sentence_end", "br", "lg", "ls", "ns", "sp", ""}
words, phones = {}, {}
for story, text in grids.items():
    tiers = read_textgrid(text)
    words[story] = []
    for start, end, label in tiers["word"]:
        if label.lower().strip("{}").strip() not in SKIP:
            words[story].append((start, end, label.lower()))
    phones[story] = []
    for start, end, label in tiers["phone"]:
        if label.lower().strip("{}").strip() not in SKIP:
            phones[story].append((start, end, label))
print("words heard:", sum(len(w) for w in words.values()))
first = pd.DataFrame(words[TEST][:10], columns=["start, s", "end, s", "word"])
table(first.round(2))
```

<pre class="tfs-printed" markdown="0"><code>words heard: 158502</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">start, s</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">end, s</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">word</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.01</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">i</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.14</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">reached</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">over</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">and</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.73</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">secretly</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">undid</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">my</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.17</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">seatbelt</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.66</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">and</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.66</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.84</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">when</td></tr></tbody></table></div>

Отклики уже предобработаны. Движения головы исправлены, записи совмещены между собой, медленный дрейф убран фильтром Савицкого–Голея с окном в две минуты, с обоих концов каждой записи срезано по 10 снимков, а каждый воксель приведён к z-оценкам, то есть к нулевому среднему и единичному разбросу<sup class="cite">[<a href="#ref-4" id="cite-5" data-ref="4" aria-label="Источник 4: LeBel, A., Wagner, L., Jain, S., et al. (2023). A natural language fMRI dataset for voxelwise encoding models. Scientific Data, 10, 555. Data: OpenNeuro ds003020, CC0; code: HuthLab/deep-fMRI-dataset, MIT.">4</a>]</sup>. Рассказ занимает один файл HDF5, снимки в нём идут по строкам, воксели по столбцам. В файле тестового рассказа отдельно сохранены ещё и все десять прослушиваний.

Двадцать гигабайт для диска бесплатного ноутбука многовато. Поэтому загрузчик читает файл, оставляет данные в памяти 16-битными числами, а сам файл удаляет. Z-оценки теряют на этом несколько тысячных стандартного отклонения, и жалеть о них не стоит.

```python
SUBJECT = "UTS01"


def load_response(story):
    url = f"{S3}/derivatives/preprocessed_data/{SUBJECT}/{story}.hf5"
    path = fetch(url, DATA / SUBJECT / f"{story}.hf5")
    size = path.stat().st_size
    with h5py.File(path, "r") as f:
        data = f["data"][:]
        repeats = f["individual_repeats"][:] if story == TEST else None
    path.unlink()  # keep the disk free: 20 GB would not fit twice
    missing = np.isnan(data).any(0)
    data = np.nan_to_num(data).astype(np.float16)  # z-scored: 0 is the voxel's mean
    if repeats is not None:
        repeats = np.nan_to_num(repeats).astype(np.float16)
    return data, repeats, size, missing


start = time.time()
responses, downloaded, missing = {}, 0, 0
with concurrent.futures.ThreadPoolExecutor(6) as pool:
    loaded = pool.map(load_response, stories)
    for story, (data, repeats, size, gaps) in zip(stories, loaded):
        responses[story] = data
        downloaded += size
        missing = missing | gaps
        if repeats is not None:
            test_repeats = repeats
minutes = (time.time() - start) / 60
print(f"downloaded {downloaded / 1e9:.1f} GB in {minutes:.1f} minutes")
n_voxels = responses[TEST].shape[1]
print("voxels:", n_voxels)
print("volumes of the test story:", responses[TEST].shape[0])
print("its ten listenings:", test_repeats.shape)
print("voxels with missing values in some story, set to zero:", int(np.sum(missing)))
```

<pre class="tfs-printed" markdown="0"><code>downloaded 20.1 GB in 1.4 minutes
voxels: 81126
volumes of the test story: 291
its ten listenings: (10, 291, 81126)
voxels with missing values in some story, set to zero: 10</code></pre>

## 3. Что видит фМРТ
{: id="3-what-fmri-measures-the-bold-signal-and-the-haemodynamic-response"}

Мыслей томограф не видит, он видит кровь. Когда нейроны на каком-то участке коры трудятся усерднее, приток крови туда растёт сильнее, чем расход кислорода, и кровь в этом месте становится богаче кислородом.

Гемоглобин с кислородом и гемоглобин без кислорода по-разному искажают магнитное поле томографа, и местный сигнал подрастает, самое большее на несколько процентов. Это и есть сигнал **BOLD** (*blood-oxygen-level dependent*, «зависящий от уровня кислорода в крови»).

Впервые его показали в 1990 году на крысах под наркозом, в поле 7 Тл<sup class="cite">[<a href="#ref-5" id="cite-6" data-ref="5" aria-label="Источник 5: Ogawa, S., Lee, T. M., Kay, A. R., &amp; Tank, D. W. (1990). Brain magnetic resonance imaging with contrast dependent on blood oxygenation. PNAS, 87(24), 9868–9872.">5</a>]</sup>. А в 1992 году сразу три группы опубликовали первые карты работающего человеческого мозга, снятые с его помощью<sup class="cite">[<a href="#ref-6" id="cite-7" data-ref="6" aria-label="Источник 6: Kwong, K. K., Belliveau, J. W., Chesler, D. A., et al. (1992). Dynamic magnetic resonance imaging of human brain activity during primary sensory stimulation. PNAS, 89(12), 5675–5679.">6</a>, <a href="#ref-7" id="cite-8" data-ref="7" aria-label="Источник 7: Ogawa, S., Tank, D. W., Menon, R., et al. (1992). Intrinsic signal changes accompanying sensory stimulation: functional brain mapping with magnetic resonance imaging. PNAS, 89(13), 5951–5955.">7</a>, <a href="#ref-8" id="cite-9" data-ref="8" aria-label="Источник 8: Bandettini, P. A., Wong, E. C., Hinks, R. S., Tikofsky, R. S., &amp; Hyde, J. S. (1992). Time course EPI of human brain function during task activation. Magnetic Resonance in Medicine, 25(2), 390–397.">8</a>]</sup>.

Сигнал этот нетороплив. После короткой вспышки активности BOLD добирается до пика за 4–6 секунд, а потом на какое-то время проваливается ниже исходного уровня<sup class="cite">[<a href="#ref-9" id="cite-10" data-ref="9" aria-label="Источник 9: Polimeni, J. R., &amp; Lewis, L. D. (2021). Imaging faster neural dynamics with fast fMRI: a need for updated models of the hemodynamic response. Progress in Neurobiology, 207, 102174.">9</a>, <a href="#ref-10" id="cite-11" data-ref="10" aria-label="Источник 10: Buxton, R. B. (2013). The physics of functional magnetic resonance imaging (fMRI). Reports on Progress in Physics, 76, 096601.">10</a>]</sup>.

Форму такого ответа называют **функцией гемодинамического отклика**. Рассказчик произносит два-три слова в секунду, так что в любой момент сигнал вокселя складывается из ответов на последнюю дюжину слов, а то и больше.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/01/ru/bold-light.png" width="760" alt="Сигнал BOLD отвечает на несколько секунд позже нейронов. Слева короткая вспышка активности в нулевую секунду и отклик на неё: к этому месту прибывает богатая кислородом кровь, канонический гемодинамический отклик достигает пика примерно через 5 секунд, около 16-й секунды опускается ниже всего, а потом возвращается к исходному уровню. Точками отмечены снимки томографа, по одному каждые 2 секунды. Справа первые 12 секунд рассказа: каждое слово вызывает такой же отклик, а сигнал равен их сумме" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/01/ru/bold-dark.png" width="760" alt="Сигнал BOLD отвечает на несколько секунд позже нейронов. Слева короткая вспышка активности в нулевую секунду и отклик на неё: к этому месту прибывает богатая кислородом кровь, канонический гемодинамический отклик достигает пика примерно через 5 секунд, около 16-й секунды опускается ниже всего, а потом возвращается к исходному уровню. Точками отмечены снимки томографа, по одному каждые 2 секунды. Справа первые 12 секунд рассказа: каждое слово вызывает такой же отклик, а сигнал равен их сумме" loading="lazy">

Воксель к тому же велик. По оценке Никоса Логотетиса, «в типичном вокселе фМРТ без сглаживания, объёмом 55 мкл, помещается 5,5 миллиона нейронов, от 22 до 55 миллиардов синапсов, 22 км дендритов и 220 км аксонов»<sup class="cite">[<a href="#ref-11" id="cite-12" data-ref="11" aria-label="Источник 11: Logothetis, N. K. (2008). What we can do and what we cannot do with fMRI. Nature, 453, 869–878.">11</a>]</sup>.

Наши воксели втрое меньше. Но и в каждом из них живёт целая толпа, и что бы ни нашла модель кодирования, найдёт она это в кровоснабжении, одном на всех.

Выходит, модели, которая предсказывает фМРТ во время рассказа, приходится справляться с двумя неудобствами. Мозг отвечает с опозданием на секунды, а каждый его ответ ещё и размазан секунд на десять вперёд.

Но прежде вопрос попроще: какая часть того, что записал томограф, вообще относится к рассказу?

```python
def correlation(a, b):  # Pearson's r of every column of a with the same column of b
    a = a - a.mean(0, keepdim=True)
    b = b - b.mean(0, keepdim=True)
    return (a * b).sum(0) / (a.norm(dim=0) * b.norm(dim=0) + 1e-8)


repeats = torch.from_numpy(test_repeats).to(device).float()  # (listenings, volumes, voxels)
rng = np.random.default_rng(SEED)
split_half = torch.zeros(n_voxels, device=device)
for _ in range(50):
    order = rng.permutation(len(repeats))
    half_a = repeats[order[:5]].mean(0)
    half_b = repeats[order[5:]].mean(0)
    split_half += correlation(half_a, half_b) / 50
split_half = split_half.cpu().numpy()
best = int(np.argmax(split_half))
print("most repeatable voxel:", best, f"split-half r = {split_half[best]:.2f}")
print(f"median voxel: r = {np.median(split_half):.3f}")
```

<pre class="tfs-printed" markdown="0"><code>most repeatable voxel: 37233 split-half r = 0.85
median voxel: r = 0.061</code></pre>

```python
seconds = 11 + 2 * np.arange(test_repeats.shape[1])  # the volume's time in the story
fig, ax = plt.subplots(figsize=(11, 3.2))
for k in range(len(test_repeats)):
    ax.plot(seconds, test_repeats[k, :, best], color=COLORS["dec"], lw=0.7, alpha=0.25)
mean_of_ten = test_repeats[:, :, best].astype(np.float32).mean(0)
ax.plot(seconds, mean_of_ten, color=COLORS["dec"], lw=2, label="mean of ten")
ax.set_xlabel("seconds into the story")
ax.set_ylabel("response, z-score")
ax.set_xlim(seconds[0], seconds[-1])
ax.legend(loc="upper right")
ax.set_title("One voxel, ten listenings of the same story")
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/ru/output-01.png" alt="Один воксель десять раз слушает один и тот же рассказ. Слева направо идут секунды от начала рассказа, снизу вверх растёт отклик в z-оценках; бледными линиями нарисованы отдельные прослушивания, тёмной их среднее" loading="lazy">

Бледным нарисованы десять прослушиваний, тёмным их среднее. Раз за разом воксель отвечает на рассказ одинаково, и раз за разом поверх ответа ложится новая рябь.

Повторяющаяся часть и есть ответ мозга на рассказ. Рябь же для любой модели рассказа остаётся шумом.

## 4. Сколько в сигнале шума
{: id="4-how-much-of-the-signal-is-noise"}

Рябь по рассказу не предскажешь, поэтому корреляция r на тестовом рассказе ни у какой модели не поднимется выше некоторой границы. Эта граница называется **потолком шума** (noise ceiling), и у каждого вокселя она своя. Без неё r, равное 0,3, ни о чём не говорит: для вокселя с потолком 0,35 результат блестящий, а для вокселя с потолком 0,9 слабый.

Оценим её общепринятым способом. Разделим десять прослушиваний пополам, по пять, найдём корреляцию между средними двух половин и усредним её по 50 случайным делениям.

Так мы узнаем надёжность среднего по пяти прослушиваниям. Но проверять модель мы будем на среднем по всем десяти, а оно надёжнее. Поправку даёт формула Спирмена–Брауна, взятая из двух статей 1910 года, посвящённых, между прочим, измерению умственных способностей<sup class="cite">[<a href="#ref-12" id="cite-13" data-ref="12" aria-label="Источник 12: Spearman, C. (1910). Correlation calculated from faulty data. British Journal of Psychology, 3(3), 271–295.">12</a>, <a href="#ref-13" id="cite-14" data-ref="13" aria-label="Источник 13: Brown, W. (1910). Some experimental results in the correlation of mental abilities. British Journal of Psychology, 3(3), 296–322.">13</a>]</sup>:

$$\rho_{k} = \frac{k\,r}{1 + (k - 1)\,r}$$

Здесь $$r$$ — надёжность одной части, то есть корреляция между двумя половинами; $$k$$ — число таких частей в итоговом среднем, у нас их две; $$\rho_k$$ — надёжность полного среднего. При $$k = 2$$ формула превращается в $$2r / (1 + r)$$.

Потолок равен квадратному корню из этой надёжности. Даже безупречная модель предскажет лишь повторяющуюся часть отклика, а корреляция этой части с измеренным средним равна $$\sqrt{\rho_k}$$<sup class="cite">[<a href="#ref-14" id="cite-15" data-ref="14" aria-label="Источник 14: Schoppe, O., Harper, N. S., Willmore, B. D. B., King, A. J., &amp; Schnupp, J. W. H. (2016). Measuring the performance of neural models. Frontiers in Computational Neuroscience, 10.">14</a>, <a href="#ref-15" id="cite-16" data-ref="15" aria-label="Источник 15: van Bree, S., Styrnal, M., &amp; Hebart, M. N. (2026). How much variance does your model explain? A clarifying note on the use of split-half reliability for computing noise ceilings. PLOS Computational Biology, 22(12), e1014999.">15</a>]</sup>.

Верить формуле на слово необязательно. Испытаем её на вокселе, который выдумаем сами и чей истинный сигнал нам поэтому известен.

```python
toy = np.random.default_rng(0)
signal = toy.standard_normal(300)
listenings = signal + 2.0 * toy.standard_normal((10, 300))  # noise twice as strong
half_r = np.corrcoef(listenings[:5].mean(0), listenings[5:].mean(0))[0, 1]
predicted = 2 * half_r / (1 + half_r)  # Spearman-Brown, from 5 listenings to 10
truth = np.corrcoef(signal, listenings.mean(0))[0, 1] ** 2
print(f"split-half r: {half_r:.3f}")
print(f"reliability of the mean of ten, predicted: {predicted:.3f}")
print(f"the same, measured against the true signal: {truth:.3f}")
```

<pre class="tfs-printed" markdown="0"><code>split-half r: 0.569
reliability of the mean of ten, predicted: 0.725
the same, measured against the true signal: 0.735</code></pre>

Предсказание по половинам, пять на пять, сошлось с надёжностью, измеренной по истинному сигналу, с точностью до шума, от которого при 300 отсчётах никуда не деться. Теперь то же самое для 81 126 настоящих вокселей.

```python
reliability = 2 * split_half / (1 + split_half)
ceiling = np.sqrt(np.clip(reliability, 0, None))  # the best r any model can reach
test_mean = test_repeats.astype(np.float32).mean(0)
print(f"ceiling of the median voxel: {np.median(ceiling):.2f}")
for threshold in [0.3, 0.5, 0.7]:
    print(f"voxels with a ceiling above {threshold}: {(ceiling > threshold).mean():.1%}")
```

<pre class="tfs-printed" markdown="0"><code>ceiling of the median voxel: 0.34
voxels with a ceiling above 0.3: 58.5%
voxels with a ceiling above 0.5: 17.7%
voxels with a ceiling above 0.7: 3.0%</code></pre>

У медианного вокселя потолок невысок, и выше 0,5 он лишь у меньшинства. Это меньшинство мы и будем называть **надёжными вокселями**, а главным числом каждой модели станет среднее по ним. Отобраны они по одним только десяти прослушиваниям, ещё до всякой модели, так что ни одна модель не сможет подобрать себе воксели по вкусу.

### Воксели ложатся на карту коры
{: id="putting-voxels-on-a-map-of-the-cortex"}

Список с номерами вокселей читателю ничего не скажет. Другое дело карта.

Кора похожа на скомканный лист, и лист нашего слушателя лаборатория восстановила по анатомическому снимку. Одна сетка идёт по границе с белым веществом, другая по внешней, пиальной поверхности, а ещё один вариант той же сетки разрезан и расправлен на плоскости. Каждая вершина есть во всех трёх.

Для каждой вершины мы пройдём по прямой от границы белого вещества до пиальной поверхности, в 16 местах через равные промежутки посмотрим, в какой воксель попали, и усредним найденное.

Так значение каждого вокселя ложится на лист, и остаётся нарисовать плоскую сетку, чтобы вся кора обоих полушарий поместилась на странице. Библиотека pycortex из той же лаборатории делает это аккуратнее, но главное укладывается в несколько строк.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/01/ru/surface-light.png" width="760" alt="От вокселей к плоской карте коры. Слева разрез складчатого листа коры, толщина которого между белым веществом и пиальной поверхностью всего несколько миллиметров. Для каждой точки сетки на отрезке между двумя поверхностями берут несколько мест через равные промежутки, находят воксель, в который попало каждое, и усредняют значения. Справа та же сетка, разрезанная и расправленная, даёт карту всей коры одного полушария" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/01/ru/surface-dark.png" width="760" alt="От вокселей к плоской карте коры. Слева разрез складчатого листа коры, толщина которого между белым веществом и пиальной поверхностью всего несколько миллиметров. Для каждой точки сетки на отрезке между двумя поверхностями берут несколько мест через равные промежутки, находят воксель, в который попало каждое, и усредняют значения. Справа та же сетка, разрезанная и расправленная, даёт карту всей коры одного полушария" loading="lazy">

```python
DB = f"{S3}/derivatives/pycortex-db/{SUBJECT}"
XFM = f"transforms/{SUBJECT}_auto"
files = [f"{XFM}/mask_thick.nii.gz", f"{XFM}/matrices.xfm", "surface-info/curvature.npz",
         "overlays.svg"]
for hemi in ["lh", "rh"]:
    files += [f"surfaces/{kind}_{hemi}.gii" for kind in ["wm", "pia", "flat"]]
for name in files:
    fetch(f"{DB}/{name}", DATA / "pycortex" / name)
CORTEX = DATA / "pycortex"
mask = nib.load(CORTEX / XFM / "mask_thick.nii.gz").get_fdata().T > 0  # (z, y, x)
voxel_number = np.full(mask.shape, -1)
voxel_number[mask] = np.arange(mask.sum())
assert mask.sum() == n_voxels  # the responses are the voxels of this mask, in this order
coord = np.array(json.loads((CORTEX / XFM / "matrices.xfm").read_text())["coord"])
print("surface millimetres to voxel indices:")
print(coord.round(3))
```

<pre class="tfs-printed" markdown="0"><code>surface millimetres to voxel indices:
[[-3.8000e-01  3.7000e-02  3.0000e-03  4.3721e+01]
 [-3.7000e-02 -3.8000e-01 -1.8000e-02  3.5814e+01]
 [ 1.0000e-03 -1.8000e-02  3.8400e-01  2.2627e+01]
 [ 0.0000e+00  0.0000e+00  0.0000e+00  1.0000e+00]]</code></pre>

```python
def read_surface(kind, hemi):
    gifti = nib.load(CORTEX / "surfaces" / f"{kind}_{hemi}.gii")
    return gifti.darrays[0].data.astype(float), gifti.darrays[1].data


def line_samples(hemi, n_points=16):
    wm, _ = read_surface("wm", hemi)
    pia, _ = read_surface("pia", hemi)
    depth = np.linspace(0, 1, n_points)[:, None, None]
    points = wm[None] * (1 - depth) + pia[None] * depth  # (depth, vertex, xyz)
    ijk = np.rint(points @ coord[:3, :3].T + coord[:3, 3]).astype(int)
    x, y, z = ijk[..., 0], ijk[..., 1], ijk[..., 2]
    inside = (x >= 0) & (y >= 0) & (z >= 0)
    inside &= (x < mask.shape[2]) & (y < mask.shape[1]) & (z < mask.shape[0])
    x, y, z = np.where(inside, x, 0), np.where(inside, y, 0), np.where(inside, z, 0)
    return np.where(inside, voxel_number[z, y, x], -1)  # -1: outside the mask


curvature = np.load(CORTEX / "surface-info" / "curvature.npz")
hemis = {}
for hemi, side in [("lh", "left"), ("rh", "right")]:
    flat, faces = read_surface("flat", hemi)
    hemis[hemi] = dict(samples=line_samples(hemi), x=flat[:, 0], y=flat[:, 1], faces=faces,
                       folds=curvature[side])
hemis["lh"]["x"] -= hemis["lh"]["x"].max()  # the left hemisphere ends at x = 0
hemis["rh"]["x"] -= hemis["rh"]["x"].min()  # and the right one starts there, as in pycortex
for hemi in hemis:
    seen = (hemis[hemi]["samples"] >= 0).any(0).mean()
    print(f"{hemi}: {len(hemis[hemi]['x']):,} vertices, {seen:.1%} of them see a voxel")
```

<pre class="tfs-printed" markdown="0"><code>lh: 134,483 vertices, 100.0% of them see a voxel
rh: 134,326 vertices, 100.0% of them see a voxel</code></pre>

К плоской карте приложены ориентиры: авторы данных обвели на коре этого человека отдельные области и сохранили контуры рисунком Inkscape поверх карты.

Страница рисунка точно совпадает по размеру с расправленной корой, поэтому контуры переводятся в координаты карты растяжением и переворотом. Нарисованы они всего четырьмя командами SVG, и функция ниже понимает ровно эти четыре.

```python
TOKEN = re.compile(r"[MmLlCcZz]|-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def bezier(points, t):
    while len(points) > 1:  # de Casteljau: mix neighbours until one point is left
        points = [(1 - t) * points[k] + t * points[k + 1] for k in range(len(points) - 1)]
    return points[0]


def step(kind, relative, x, y, values):
    if relative:  # every number of a lowercase command is an offset from the current point
        values = [v + (x if k % 2 == 0 else y) for k, v in enumerate(values)]
    if kind == "C":  # a cubic curve: two control points and an end, drawn as 8 points
        controls = [np.array([x, y])] + [np.array(values[k:k + 2]) for k in (0, 2, 4)]
        points = [tuple(bezier(controls, t)) for t in np.linspace(0, 1, 9)[1:]]
    else:
        points = [(values[0], values[1])]
    return points[-1][0], points[-1][1], points
```

```python
def svg_path(d):
    tokens = TOKEN.findall(d)
    shapes, line = [], []
    x, y, start, command, i = 0.0, 0.0, (0.0, 0.0), "M", 0
    while i < len(tokens):
        if tokens[i].isalpha():
            command = tokens[i]
            i += 1
            if command in "Zz":
                shapes.append(line + [start])
                line = []
                x, y = start
                continue
        kind = command.upper()
        n = 6 if kind == "C" else 2
        values = [float(t) for t in tokens[i:i + n]]
        i += n
        x, y, points = step(kind, command.islower(), x, y, values)
        if kind == "M":
            if line:
                shapes.append(line)
            line, start = [], (x, y)
            command = "l" if command == "m" else "L"  # pairs after a move are lines
        line += points
    if line:
        shapes.append(line)
    return shapes
```

```python
overlay = (CORTEX / "overlays.svg").read_text(encoding="utf-8")
page_w = float(re.search(r'\swidth="([\d.]+)"', overlay).group(1))
page_h = float(re.search(r'\sheight="([\d.]+)"', overlay).group(1))


def read_layer(layer):
    part = overlay.split(f'inkscape:label="{layer}"', 1)[1]
    part = part.split('inkscape:label="labels"')[0]
    found = {}
    for name, body in re.findall(r'inkscape:label="([^"]+)"[^>]*>(.*?)</g>', part, re.S):
        for d in re.findall(r'\sd="([^"]+)"', body):
            found[name] = found.get(name, []) + svg_path(d)
    return found


all_x = np.concatenate([hemis["lh"]["x"], hemis["rh"]["x"]])
all_y = np.concatenate([hemis["lh"]["y"], hemis["rh"]["y"]])


def page_to_flat(points):  # the page spans the flat cortex exactly, with y pointing down
    points = np.array(points)
    x = all_x.min() + points[:, 0] / page_w * (all_x.max() - all_x.min())
    y = all_y.max() - points[:, 1] / page_h * (all_y.max() - all_y.min())
    return x, y


regions = read_layer("rois")
regions.pop("shapes", None)
print("regions outlined by the dataset's authors:", ", ".join(sorted(regions)))
```

<pre class="tfs-printed" markdown="0"><code>regions outlined by the dataset&#x27;s authors: AC, Broca, EBA, FEF, FFA, FO, IFSFP, IPS, M1F, M1H, OFA, PMvh, PPA, RSC, S1F, S1H, S1M, S2F, S2H, S2M, SMFA, TOS, hMT, sPMv</code></pre>

Несколько областей мы оставим на карте для ориентировки. Буквами AC подписана слуховая кора, словом Broca отмечена зона Брока, а sPMv обозначает речевой участок вентральной премоторной коры.

FEF (лобные глазодвигательные поля) и IPS (внутритеменная борозда) ведают вниманием и движениями глаз. PPA, FFA и RSC относятся к зрению и откликаются на места, лица и сцены.

```python
GAP = 14  # millimetres of page between the hemispheres
SHOWN = ["AC", "Broca", "sPMv", "IPS", "FEF", "PPA", "FFA", "RSC"]


def hex_rgb(code):
    return np.array([int(code[k:k + 2], 16) / 255 for k in (1, 3, 5)])


def course_colormap(color):  # from the page's background to one of the course's colours
    return LinearSegmentedColormap.from_list("course", [COLORS["card"], color])


def mean_of_valid(x, axis):  # NaN where nothing is valid, without numpy's warning
    valid = np.isfinite(x)
    total = np.where(valid, x, 0).sum(axis)
    count = valid.sum(axis)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def vertex_values(hemi, values):  # each vertex: the mean of the voxels its line passes
    samples = hemis[hemi]["samples"]
    picked = np.where(samples >= 0, values[np.maximum(samples, 0)], np.nan)
    return mean_of_valid(picked, 0)


def paint(ax, values, vmin, vmax, color):
    gyrus, sulcus = hex_rgb(COLORS["card_alt"]), hex_rgb(COLORS["grid"])
    ink = hex_rgb(color)
    for hemi, shift in [("lh", -GAP / 2), ("rh", GAP / 2)]:
        h = hemis[hemi]
        face = mean_of_valid(vertex_values(hemi, values)[h["faces"]], 1)
        strength = np.nan_to_num(np.clip((face - vmin) / (vmax - vmin), 0, 1))[:, None]
        folded = (h["folds"][h["faces"]].mean(1) > 0)[:, None]  # sulci a shade darker
        rgb = np.where(folded, sulcus, gyrus) * (1 - strength) + ink * strength
        corners = np.stack([h["x"][h["faces"]] + shift, h["y"][h["faces"]]], -1)
        ax.add_collection(PolyCollection(corners, facecolors=rgb, edgecolors=rgb, lw=0.2))
```

```python
def outline(ax, names):
    for name in names:
        for points in regions.get(name, []):
            x, y = page_to_flat(points)
            x = x + np.where(x < 0, -GAP / 2, GAP / 2)
            ax.plot(x, y, color=COLORS["ink"], lw=0.6, alpha=0.6)
            ax.text(x.mean(), y.mean(), name, fontsize=7.5, ha="center", va="center",
                    color=COLORS["ink"])


def colour_bar(ax, vmin, vmax, color, label):
    bar = ax.inset_axes([0.41, -0.05, 0.18, 0.035])
    ramp = np.linspace(0, 1, 64)[None, :, None]
    bar.imshow(hex_rgb(COLORS["card_alt"]) * (1 - ramp) + hex_rgb(color) * ramp,
               aspect="auto", extent=(vmin, vmax, 0, 1))
    bar.set_yticks([])
    bar.set_xticks([vmin, vmax])
    bar.tick_params(labelsize=8)
    bar.grid(False)
    for spine in bar.spines.values():
        spine.set_visible(False)
    bar.set_title(label, fontsize=8.5, color=COLORS["muted"], loc="center", pad=3)
```

```python
def cortex_map(values, title, vmin, vmax, color, label, ax=None, names=SHOWN):
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4.2))
    paint(ax, values, vmin, vmax, color)
    outline(ax, names)
    x = np.concatenate([hemis["lh"]["x"] - GAP / 2, hemis["rh"]["x"] + GAP / 2])
    left, right = np.quantile(x, [0.0001, 0.9999])  # a few stray triangles lie far out
    ax.set_xlim(left - 4, right + 4)
    ax.set_ylim(all_y.min() - 4, all_y.max() + 4)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(title)
    ax.text(left, all_y.min(), "left hemisphere", fontsize=9, color=COLORS["muted"])
    ax.text(right, all_y.min(), "right hemisphere", fontsize=9, color=COLORS["muted"],
            ha="right")
    colour_bar(ax, vmin, vmax, color, label)
    return ax


cortex_map(ceiling, "How well a perfect model of the story could predict each voxel", 0.2,
           0.8, COLORS["dec"], "noise ceiling, r")
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/ru/output-02.png" alt="Насколько точно идеальная модель рассказа предсказала бы отклик каждого вокселя. На плоских картах левого и правого полушарий чем краснее место, тем выше потолок шума; ярче всего слуховая кора (AC), но красные пятна расходятся далеко за её пределы" loading="lazy">

Моделей ещё нет, а карта уже показывает, насколько сильно рассказ управляет корой. Ярче всего горит слуховая кора, как ей и положено: она следит за самим звуком.

Но надёжные пятна расходятся далеко за её пределы: вдоль височной доли, в теменную кору позади неё и в лобную долю, причём в обоих полушариях. Со стороны человек просто лежит и слушает, а работы хватает немалой части коры.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Корреляция модели с вокселем что-то значит только рядом с потолком этого вокселя. В большинстве статей потолок приводят, а вы проверьте, посчитан ли он по тем же данным, на которых испытывали модель.
</div>

## 5. У слов и у томографа разные часы
{: id="5-words-and-brain-volumes-run-on-different-clocks"}

Слова звучат когда придётся, по два-три в секунду, а снимки мозга приходят ровно раз в 2 секунды. Регрессии же нужна одна строка признаков на каждый снимок, поэтому признаки слов сначала придётся перевести на часы томографа.

Напрашивается простой способ: сложить слова, попавшие в каждый промежуток длиной 2 секунды. Он работает, но забывает, *когда* внутри промежутка прозвучало слово, и слово у самого края перескакивает из одного снимка в соседний.

В лаборатории Хута переход сделали плавным. Каждый снимок получает взвешенную сумму слов вокруг своей середины, а веса даёт **фильтр Ланцоша**, то есть идеальный фильтр нижних частот (sinc), обрезанный до трёх лепестков.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/01/ru/resample-light.png" width="760" alt="Фильтр Ланцоша переводит слова на часы томографа. Слова звучат через неровные промежутки, по несколько в секунду, а томограф делает снимок каждые 2 секунды. Для каждого снимка слова вокруг него взвешивает фильтр Ланцоша, то есть sinc с тремя лепестками: слова у середины снимка значат больше всего, слова в нескольких секундах от неё значат мало, иногда с отрицательным весом, а дальше 6 секунд не значат ничего. Признаки снимка равны взвешенной сумме векторов его слов" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/01/ru/resample-dark.png" width="760" alt="Фильтр Ланцоша переводит слова на часы томографа. Слова звучат через неровные промежутки, по несколько в секунду, а томограф делает снимок каждые 2 секунды. Для каждого снимка слова вокруг него взвешивает фильтр Ланцоша, то есть sinc с тремя лепестками: слова у середины снимка значат больше всего, слова в нескольких секундах от неё значат мало, иногда с отрицательным весом, а дальше 6 секунд не значат ничего. Признаки снимка равны взвешенной сумме векторов его слов" loading="lazy">

$$L(t) = \frac{a \sin(\pi f t)\,\sin(\pi f t / a)}{\pi^2 f^2 t^2}, \qquad L(0) = 1, \qquad L(t) = 0 \text{ при } \lvert f t\rvert > a$$

Здесь $$t$$ — время от середины снимка до слова в секундах; $$f$$ — частота среза, один цикл на снимок, то есть $$1/2$$ Гц, и потому нули фильтра приходятся на середины соседних снимков; $$a = 3$$ — число оставленных лепестков, так что слова дальше 6 секунд никакого веса не получают.

Веса мы не нормируем, и это важно: когда рассказчик частит, сумма у снимка получается больше, чем во время паузы.

```python
TR = 2.0  # seconds between volumes


def lanczos(t, window=3, cutoff=1 / TR):
    t = np.asarray(t, dtype=np.float64) * cutoff
    with np.errstate(divide="ignore", invalid="ignore"):
        w = window * np.sin(np.pi * t) * np.sin(np.pi * t / window) / (np.pi ** 2 * t ** 2)
    w[t == 0] = 1.0
    w[np.abs(t) > window] = 0.0
    return w


offsets = np.array([0, 0.5, 1, 2, 3, 4, 5, 6, 7])
print("seconds from the volume:", offsets)
print("weight of a word there: ", lanczos(offsets).round(3))
```

<pre class="tfs-printed" markdown="0"><code>seconds from the volume: [0.  0.5 1.  2.  3.  4.  5.  6.  7. ]
weight of a word there:  [ 1.     0.89   0.608  0.    -0.135 -0.     0.024  0.     0.   ]</code></pre>

Слово у самой середины снимка засчитывается целиком, слово в 2 или 4 секундах от неё не весит ничего, а слова между этими точками учитываются частично, некоторые даже с минусом. Теперь построим для каждого рассказа матрицу, где строка соответствует снимку, а столбец слову.

```python
def volume_times(story):  # the centre of every volume, in seconds from the story's start
    return np.arange(respdict[story]) * TR - 10 + TR / 2  # the story starts 10 s in


def middles(events):
    return np.array([(start + end) / 2 for start, end, _ in events])


TRIM = slice(10, -10)  # the lab cut 10 volumes at each end of every scan; we cut them too
resampler, phone_resampler = {}, {}
for story in stories:
    times = volume_times(story)
    resampler[story] = lanczos(times[:, None] - middles(words[story])[None, :])
    resampler[story] = resampler[story].astype(np.float32)  # half the memory of float64
    phone_resampler[story] = lanczos(times[:, None] - middles(phones[story])[None, :])
    assert resampler[story][TRIM].shape[0] == responses[story].shape[0]
print("volumes x words, the test story:", resampler[TEST].shape)
```

<pre class="tfs-printed" markdown="0"><code>volumes x words, the test story: (311, 1839)</code></pre>

Лаборатория опубликовала свой код, и мы можем сверить с ним наш, как в уроках об архитектурах сверяли модель с её настоящими весами. Файл читаем из одного зафиксированного коммита.

```python
HUTH = "https://raw.githubusercontent.com/HuthLab/deep-fMRI-dataset"
COMMIT = "eaaa5cd186e0222c374f58adf29ed13ab66cc02a"
path = fetch(f"{HUTH}/{COMMIT}/encoding/ridge_utils/interpdata.py", DATA / "interpdata.py")
spec = importlib.util.spec_from_file_location("interpdata", path)
interpdata = importlib.util.module_from_spec(spec)
spec.loader.exec_module(interpdata)
probe = np.random.default_rng(1).standard_normal((len(words[TEST]), 5))
times, mids = volume_times(TEST), middles(words[TEST])
theirs = interpdata.lanczosinterp2D(probe, mids, times, window=3)
ours = lanczos(times[:, None] - mids[None, :]) @ probe
print(f"largest difference from the lab's code: {np.abs(theirs - ours).max():.1e}")
assert np.allclose(theirs, ours, atol=1e-6)
```

<pre class="tfs-printed" markdown="0"><code>largest difference from the lab&#x27;s code: 0.0e+00</code></pre>

## 6. Первая модель умеет только считать слова
{: id="6-a-first-encoding-model-from-the-rate-of-words"}

Проще всего описать речь её количеством. Подайте в фильтр по 1 на каждое слово, и он вернёт темп слов, то есть сколько их пришлось на каждый снимок. Точно так же фонемы дадут темп фонем. С моделью пока подождём и посмотрим, как воксель с самым устойчивым откликом следует за темпом слов при разных задержках.

```python
word_rate = {s: (resampler[s] @ np.ones(len(words[s])))[TRIM, None] for s in stories}
phone_rate = {}
for s in stories:
    phone_rate[s] = (phone_resampler[s] @ np.ones(len(phones[s])))[TRIM, None]
low_level = {s: np.hstack([word_rate[s], phone_rate[s]]) for s in stories}
lag_r = []
for lag in range(8):  # the most repeatable voxel against the word rate, 0 to 14 s later
    x = word_rate[TEST][: len(test_mean) - lag, 0]
    y = test_mean[lag:, best]
    lag_r.append(np.corrcoef(x, y)[0, 1])
print("lag, s:      ", [2 * k for k in range(8)])
print("correlation: ", np.round(lag_r, 2))
```

<pre class="tfs-printed" markdown="0"><code>lag, s:       [0, 2, 4, 6, 8, 10, 12, 14]
correlation:  [-0.07  0.16  0.62  0.27 -0.1  -0.02  0.08 -0.01]</code></pre>

Без задержки корреляция близка к нулю. До пика она добирается через два снимка, примерно через четыре секунды после слов, а к восьмой сходит на нет. Вот оно, гемодинамическое запаздывание, и чтобы его увидеть, хватило одного вокселя и простого подсчёта слов.

### Каждый воксель сам находит свою задержку
{: id="delays-instead-of-a-fixed-haemodynamic-response"}

Корреляция достигает пика через несколько секунд после слов, как и велит гемодинамический отклик. Учесть это можно жёстко: взять отклик стандартной формы и свернуть с ним признаки.

В лаборатории Хута поступают мягче. Модель получает признаки в нескольких копиях, с задержкой на 1, 2, 3 и 4 снимка, и каждый воксель сам решает, сколько весит каждая. Это модель с **конечной импульсной характеристикой** (finite impulse response, FIR). Воксели, где кровь отвечает быстрее или медленнее, находят в ней собственное запаздывание.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/01/ru/delays-light.png" width="760" alt="Сдвинутые копии признаков заменяют готовую форму отклика. Признаки каждого снимка скопированы четыре раза со сдвигом от одного до четырёх снимков, то есть от 2 до 8 секунд, и поставлены рядом. Тогда отклик вокселя в момент t равен взвешенной сумме того, что звучало 2, 4, 6 и 8 секунд назад. Гребневая регрессия подбирает все четыре набора весов сразу, поэтому каждый воксель находит своё запаздывание, а веса по задержкам вычерчивают его гемодинамический отклик" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/01/ru/delays-dark.png" width="760" alt="Сдвинутые копии признаков заменяют готовую форму отклика. Признаки каждого снимка скопированы четыре раза со сдвигом от одного до четырёх снимков, то есть от 2 до 8 секунд, и поставлены рядом. Тогда отклик вокселя в момент t равен взвешенной сумме того, что звучало 2, 4, 6 и 8 секунд назад. Гребневая регрессия подбирает все четыре набора весов сразу, поэтому каждый воксель находит своё запаздывание, а веса по задержкам вычерчивают его гемодинамический отклик" loading="lazy">

```python
DELAYS = [1, 2, 3, 4]  # volumes: 2, 4, 6 and 8 seconds


def zscore(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-6)


def delayed(x, delays=DELAYS):
    copies = []
    for d in delays:
        shifted = np.zeros_like(x)
        shifted[d:] = x[:len(x) - d]  # the response at t sees the words of t - d
        copies.append(shifted)
    return np.hstack(copies)


print(delayed(np.arange(1, 7, dtype=float)[:, None], [1, 2]))
```

<pre class="tfs-printed" markdown="0"><code>[[0. 0.]
 [1. 0.]
 [2. 1.]
 [3. 2.]
 [4. 3.]
 [5. 4.]]</code></pre>

### Гребневая регрессия сразу для 81 126 вокселей
{: id="ridge-regression-for-81126-voxels-at-once"}

У признаков GPT-2 будет по 768 чисел на снимок, а с четырьмя задержками по 3072. Метод наименьших квадратов, получив столько весов, подогнал бы их заодно и под часть шума. **Гребневая регрессия** (ridge) добавляет штраф $$\alpha$$ за величину весов, который прижимает их к нулю, а формула решения почти не меняется:

$$\hat W = \left(X^\top X + \alpha I\right)^{-1} X^\top Y$$

Здесь $$X$$ — признаки, снимки по строкам и признаки по столбцам (для GPT-2 их 3 072); $$Y$$ — отклики, снимки по строкам и воксели по столбцам (81 126); $$\hat W$$ — веса, по столбцу на воксель. Чем больше $$\alpha$$, тем меньше веса и тем плавнее и осторожнее предсказание. Подходящее $$\alpha$$ у каждого вокселя своё: у шумного веса приходится прижимать сильнее, чем у чистого.

Решать эту систему отдельно для 81 126 вокселей и 19 значений $$\alpha$$ было бы долго. Выручает спектральное разложение $$X^\top X$$, с ним всё обходится дёшево:

$$X^\top X = V \Lambda V^\top \quad\Rightarrow\quad \hat W = V\,(\Lambda + \alpha I)^{-1}\,V^\top X^\top Y$$

В $$V$$ собраны собственные векторы матрицы $$X^\top X$$, в $$\Lambda$$ — её собственные значения. Когда меняется $$\alpha$$, меняется только диагональ $$(\Lambda + \alpha I)^{-1}$$, а это всего лишь деление каждой строки. Поэтому всё дорогое, одно спектральное разложение и одно произведение $$V^\top X^\top Y$$, считается один раз на модель, а потом служит всем вокселям и всем $$\alpha$$.

Алгебре тоже поверим не сразу и сначала решим одну маленькую задачу тремя способами.

```python
from sklearn.linear_model import Ridge

toy = np.random.default_rng(0)
X = toy.standard_normal((200, 6))
Y = X @ toy.standard_normal((6, 3)) + toy.standard_normal((200, 3))
alpha = 10.0
direct = np.linalg.solve(X.T @ X + alpha * np.eye(6), X.T @ Y)
lam, V = np.linalg.eigh(X.T @ X)
eigen = V @ ((V.T @ X.T @ Y) / (lam + alpha)[:, None])
library = Ridge(alpha=alpha, fit_intercept=False).fit(X, Y).coef_.T
print(f"normal equations vs eigenvectors: {np.abs(direct - eigen).max():.1e}")
print(f"normal equations vs scikit-learn: {np.abs(direct - library).max():.1e}")
assert np.allclose(direct, eigen) and np.allclose(direct, library)
```

<pre class="tfs-printed" markdown="0"><code>normal equations vs eigenvectors: 1.0e-15
normal equations vs scikit-learn: 4.4e-16</code></pre>

Своё $$\alpha$$ каждый воксель выбирает на десяти обучающих рассказах, которые для этого отложены и называются **валидационными**. Затем веса с этим $$\alpha$$ подгоняются заново по всем обучающим рассказам, и модель судят один-единственный раз, на тестовом.

Делим мы рассказы целиком и отдельные снимки никогда не перемешиваем. Соседние снимки сильно коррелируют, и при случайном делении модель набрала бы очки, просто запомнив соседей<sup class="cite">[<a href="#ref-16" id="cite-17" data-ref="16" aria-label="Источник 16: Feghhi, E., Hadidi, N., Song, B., Blank, I. A., &amp; Kao, J. C. (2024). What are large language models mapping to in the brain? A case against over-reliance on brain scores. arXiv.">16</a>]</sup>.

Отклики мы один раз раскладываем на стопки, по столько вокселей, сколько видеокарта берёт за раз.

```python
train = [s for s in stories if s != TEST]
VALIDATION = train[::8][:10]  # these pick each voxel's alpha; the test story stays unseen
row_story = np.concatenate([[s] * responses[s].shape[0] for s in train])
on_validation = np.isin(row_story, VALIDATION)
CHUNK = 12288  # voxels on the GPU at a time
Y_train = []
for c in range(0, n_voxels, CHUNK):
    Y_train.append(np.vstack([responses[s][:, c:c + CHUNK] for s in train]))
del responses  # every story now lives in Y_train, about 4.6 GB in float16
print("training volumes:", len(row_story), "of which validation:", on_validation.sum())
print(f"that is {len(row_story) * TR / 3600:.1f} hours of listening")
ALPHAS = np.logspace(0, 6, 19)  # from 1 to a million, three steps per factor of ten
```

<pre class="tfs-printed" markdown="0"><code>training volumes: 27797 of which validation: 3202
that is 15.4 hours of listening</code></pre>

```python
def design(features, delays):
    xs = {s: delayed(zscore(features[s]), delays).astype(np.float32) for s in features}
    X = torch.from_numpy(np.vstack([xs[s] for s in train])).to(device)
    return X, torch.from_numpy(xs[TEST]).to(device)


def eigen(X):
    lam, V = torch.linalg.eigh(X.T @ X)
    return lam.clamp(min=0), V


def choose_alpha(lam, V, X_val, XtY, Y_val):  # per voxel: the alpha with the best val. r
    Z = V.T @ XtY
    XvV = X_val @ V
    best_r = torch.full((Y_val.shape[1],), -2.0, device=device)
    best_a = torch.zeros(Y_val.shape[1], dtype=torch.long, device=device)
    for i, alpha in enumerate(ALPHAS):
        r = correlation((XvV / (lam + alpha)) @ Z, Y_val)
        better = r > best_r
        best_r = torch.where(better, r, best_r)
        best_a = torch.where(better, i, best_a)
    return best_a, best_r
```

```python
def fit(features, delays=DELAYS, only=None, keep_prediction=False, keep_weights=False):
    X, X_test = design(features, delays)
    used = np.ones(len(row_story), bool) if only is None else np.isin(row_story, only)
    rows_fit = torch.from_numpy(used & ~on_validation).to(device)
    rows_val = torch.from_numpy(on_validation).to(device)
    rows_all = torch.from_numpy(used if only is not None else np.ones_like(used)).to(device)
    lam, V = eigen(X[rows_fit])
    lam2, V2 = eigen(X[rows_all])
    XteV = X_test @ V2
    alphas = torch.tensor(ALPHAS, dtype=torch.float32, device=device)
    out = {"r": [], "r_val": [], "alpha": [], "prediction": [], "weights": []}
    for c, chunk in enumerate(Y_train):
        Y = torch.from_numpy(chunk).to(device).float()
        XtY = X[rows_fit].T @ Y[rows_fit]
        best_a, best_r = choose_alpha(lam, V, X[rows_val], XtY, Y[rows_val])
        Z = V2.T @ (X[rows_all].T @ Y[rows_all])
        Z = Z / (lam2[:, None] + alphas[best_a][None, :])  # each voxel with its own alpha
        prediction = XteV @ Z
        truth = torch.from_numpy(test_mean[:, c * CHUNK:(c + 1) * CHUNK]).to(device)
        out["r"].append(correlation(prediction, truth).cpu())
        out["r_val"].append(best_r.cpu())
        out["alpha"].append(alphas[best_a].cpu())
        if keep_prediction:
            out["prediction"].append(prediction.cpu())
        if keep_weights:
            out["weights"].append((V2 @ Z).cpu())
    return {k: torch.cat(v, 1 if k in ("prediction", "weights") else 0).numpy()
            for k, v in out.items() if v}
```

```python
RELIABLE = ceiling > 0.5  # voxels with something to predict, chosen without any model
results = {}


def report(name, result):
    results[name] = result
    r = result["r"]
    top = np.sort(r)[-n_voxels // 100:].mean()
    print(f"{name}: mean r {r.mean():.3f}, on reliable voxels {r[RELIABLE].mean():.3f}, "
          f"best 1% of voxels {top:.3f}")


start = time.time()
report("word rate", fit(word_rate))
report("word and phoneme rate", fit(low_level))
print(f"two fits in {time.time() - start:.0f} s")
```

<pre class="tfs-printed" markdown="0"><code>word rate: mean r 0.033, on reliable voxels 0.077, best 1% of voxels 0.408
word and phoneme rate: mean r 0.042, on reliable voxels 0.106, best 1% of voxels 0.449
two fits in 5 s</code></pre>

В среднем по всем 81 126 вокселям корреляции малы: большинству из них до количества слов дела нет. На надёжных вокселях они больше, а в лучшем проценте, где воксели следуют за ритмом рассказа, один темп слов справляется вполне прилично.

Фонемы немного прибавляют. О смысле слов обе модели не знают ничего, и потому они станут точкой отсчёта, ниже которой любой модели побогаче опускаться неприлично.

А что с самими задержками? Дадим модели одиннадцать, от 0 до 20 секунд, и посмотрим, какие веса она выучит для темпа слов в тех вокселях, которые лучше всего предсказывает на валидационных рассказах.

```python
long_delays = list(range(11))  # 0 to 20 seconds
fir = fit(word_rate, delays=long_delays, keep_weights=True)
voxels = np.argsort(-fir["r_val"])[:500]  # the best by validation, not by the test story
kernel = fir["weights"][:, voxels].mean(1)
kernel = kernel / np.abs(kernel).max()
t = np.arange(0, 20.1, 0.1)
canonical = t ** 5 * np.exp(-t) / 120 - t ** 15 * np.exp(-t) / (6 * 1307674368000)
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.plot(t, canonical / canonical.max(), color=COLORS["muted"], lw=1.5, ls="--",
        label="SPM's canonical response")
ax.plot([2 * d for d in long_delays], kernel, color=COLORS["att"], marker="o",
        label="learned from word rate")
ax.axhline(0, color=COLORS["grid"], lw=1)
ax.set_xlabel("seconds after a word")
ax.set_title("The model finds the haemodynamic response on its own")
ax.legend()
plt.show()
peak = 2 * long_delays[int(np.argmax(kernel))]
print("learned peak:", peak, "s")
```

<img class="tfs-output" src="/assets/posts/cog/01/ru/output-03.png" alt="Гемодинамический отклик модель находит сама. Фиолетовая линия показывает веса, выученные по темпу слов, и достигает пика через 4 секунды после слова, а серый пунктир показывает канонический отклик SPM с пиком через 5 секунд" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>learned peak: 4 s</code></pre>

О крови модели никто не рассказывал. И всё же из одиннадцати задержек самый большой вес достался той, что стоит через 4 секунды после слова, всего за секунду до пика кривой из SPM, популярного пакета для анализа фМРТ. А ведь ту кривую подбирали по совсем другим опытам. Правда, ниже нуля выученная кривая ныряет раньше. Если же задержек четыре, от 2 до 8 секунд, у каждого вокселя остаётся простор для собственного варианта этой формы.

```python
title = "Word and phoneme rate predict the auditory cortex and little else"
cortex_map(results["word and phoneme rate"]["r"], title, 0.05, 0.5, COLORS["att"],
           "r on the test story")
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/ru/output-04.png" alt="Темп слов и фонем предсказывает слуховую кору и почти ничего больше. На плоских картах обоих полушарий чем фиолетовее место, тем выше корреляция предсказания с откликом на тестовый рассказ, и яркие пятна собрались вокруг слуховой коры (AC)" loading="lazy">

Темп слов и фонем зажигает слуховую кору обоих полушарий, а остальная к нему почти равнодушна. Слуховые области следят за звучанием речи, и планку для всего, что будет дальше, задают они.

<div class="callout" markdown="1">
<p class="callout-label">Для инженеров</p>

Вот и весь мотор, на котором ездят «оценки сходства с мозгом». Матрица $$X$$ у вокселей общая, различаются они только $$Y$$ и $$\alpha$$, поэтому одного спектрального разложения на набор признаков хватает на все 81 126 вокселей и все 19 штрафов. Две подгонки для всей коры занимают на бесплатной видеокарте считаные секунды.
</div>

## 7. GPT-2 берётся за языковую сеть мозга
{: id="7-gpt-2s-features-predict-the-language-network"}

Настала очередь признаков, которые прославили модели кодирования. GPT-2 вышла из стен OpenAI в феврале 2019 года<sup class="cite">[<a href="#ref-17" id="cite-18" data-ref="17" aria-label="Источник 17: Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., &amp; Sutskever, I. (2019). Language models are unsupervised multitask learners. OpenAI.">17</a>]</sup>.

У самой маленькой версии 12 слоёв по 768 чисел и около 124 млн параметров. В статье указано 117 млн, но позже OpenAI призналась, что обсчиталась. Каждый слой выдаёт на каждый токен по вектору, и каждый такой вектор уже видел все предыдущие токены.

Слово мы заменим вектором его последнего токена на одном из слоёв.

В расшифровках нет ни заглавных букв, ни знаков препинания, поэтому GPT-2 читает рассказ в том виде, в каком его записал выравниватель: слова строчными буквами через пробел.

```python
def word_tokens(tokenizer, story):  # token ids of the story, and where each word ends
    ids, ends = [], []
    for i, (_, _, w) in enumerate(words[story]):
        first_word_bare = i == 0 and tokenizer.bos_token_id is None
        text = w if first_word_bare else " " + w
        ids += tokenizer(text, add_special_tokens=False).input_ids
        ends.append(len(ids) - 1)
    return ids, np.array(ends)


tokenizer = AutoTokenizer.from_pretrained("gpt2")
ids, ends = word_tokens(tokenizer, TEST)
shown = ids[:16]
last_of_word = set(ends.tolist())
token_chips([[tokenizer.decode([i]) for i in shown]], ids=[shown],
            strong=lambda row, col, token: col in last_of_word, max_width=700)
print("tokens per word in the test story:", round(len(ids) / len(ends), 2))
```

<pre class="tfs-printed" markdown="0"><code>tokens per word in the test story: 1.07</code></pre>

<img class="tfs-output" src="/assets/posts/cog/01/output-05.png" alt="Первые шестнадцать токенов тестового рассказа. Под каждой плашкой стоит номер токена, тёмным выделены последние токены слов: слово undid распалось на und и id, а seatbelt на seat и belt" loading="lazy">

Большинству слов хватает одного токена, а длинное или редкое распадается на два. Вектор слова берём с последнего токена, он выделен тёмным: только здесь модель впервые прочла слово целиком.

```python
def batch_of(sequences):  # right-padded ids and the mask that hides the padding
    n = max(len(x) for x in sequences)
    ids = torch.zeros((len(sequences), n), dtype=torch.long)
    mask = torch.zeros((len(sequences), n), dtype=torch.long)
    for j, x in enumerate(sequences):
        ids[j, :len(x)] = torch.tensor(x)
        mask[j, :len(x)] = 1
    return ids.to(device), mask.to(device)


def windows(n_tokens, body, stride):  # (start, first kept, end) of every window
    starts = list(range(0, max(1, n_tokens - (body - stride)), stride))
    spans = []
    for k, s in enumerate(starts):
        keep = 0 if k == 0 else body - stride  # later windows keep only their last tokens
        spans.append((s, s + keep, min(s + body, n_tokens)))
    return spans


print(windows(1200, 511, 256))
```

<pre class="tfs-printed" markdown="0"><code>[(0, 0, 511), (256, 511, 767), (512, 767, 1023), (768, 1023, 1200)]</code></pre>

Рассказ длиннее окна GPT-2 в 1024 токена, а слово ближе к концу всё равно должно видеть то, что звучало раньше. Поэтому рассказ проходит через модель внахлёст, окнами по 511 токенов плюс начальный токен GPT-2, и новое окно начинается через каждые 256 токенов.

От каждого окна, кроме первого, остаются только последние 256 позиций. Так любое слово, если оно стоит не в самом начале рассказа, видит позади себя не меньше 255 токенов, то есть пару сотен слов.

```python
def story_states(model, tokenizer, story, layers, body=511, stride=256, batch=8, half=True):
    ids, ends = word_tokens(tokenizer, story)
    bos = [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
    states = np.zeros((len(layers), len(ids), model.config.hidden_size), np.float32)
    spans = windows(len(ids), body, stride)
    for b in range(0, len(spans), batch):
        group = spans[b:b + batch]
        inputs, mask = batch_of([bos + ids[s:e] for s, _, e in group])
        with torch.autocast("cuda", dtype=torch.float16, enabled=half and device == "cuda"):
            hidden = model(input_ids=inputs, attention_mask=mask, output_hidden_states=True)
        for j, (s, k, e) in enumerate(group):
            for li, layer in enumerate(layers):
                h = hidden.hidden_states[layer][j, len(bos) + k - s:len(bos) + e - s]
                states[li, k:e] = h.float().cpu().numpy()
    return states[:, ends]  # one vector per word: the state at its last token


def features(name, layers, model=None, half=True):
    tokenizer = AutoTokenizer.from_pretrained("gpt2" if model is not None else name)
    if model is None:
        model = AutoModel.from_pretrained(name).to(device).eval()
    out = {layer: {} for layer in layers}
    for story in stories:
        states = story_states(model, tokenizer, story, layers, half=half)
        assert np.isfinite(states).all(), f"{name} overflowed in float16 on {story}"
        for li, layer in enumerate(layers):
            out[layer][story] = (resampler[story] @ states[li])[TRIM]
    return out


start = time.time()
gpt2 = features("gpt2", list(range(13)))
print(f"GPT-2's 13 layers for every word of every story: {time.time() - start:.0f} s")
```

<pre class="tfs-printed" markdown="0"><code>GPT-2&#x27;s 13 layers for every word of every story: 37 s</code></pre>

```python
start = time.time()
for layer in gpt2:
    report(f"GPT-2 layer {layer}", fit(gpt2[layer]))
print(f"13 models of 81,126 voxels in {time.time() - start:.0f} s")
```

<pre class="tfs-printed" markdown="0"><code>GPT-2 layer 0: mean r 0.114, on reliable voxels 0.254, best 1% of voxels 0.586
GPT-2 layer 1: mean r 0.122, on reliable voxels 0.263, best 1% of voxels 0.584
GPT-2 layer 2: mean r 0.126, on reliable voxels 0.271, best 1% of voxels 0.594
GPT-2 layer 3: mean r 0.117, on reliable voxels 0.269, best 1% of voxels 0.589
GPT-2 layer 4: mean r 0.117, on reliable voxels 0.274, best 1% of voxels 0.588
GPT-2 layer 5: mean r 0.113, on reliable voxels 0.275, best 1% of voxels 0.590
GPT-2 layer 6: mean r 0.112, on reliable voxels 0.276, best 1% of voxels 0.587
GPT-2 layer 7: mean r 0.114, on reliable voxels 0.283, best 1% of voxels 0.594
GPT-2 layer 8: mean r 0.113, on reliable voxels 0.282, best 1% of voxels 0.587
GPT-2 layer 9: mean r 0.110, on reliable voxels 0.281, best 1% of voxels 0.584
GPT-2 layer 10: mean r 0.110, on reliable voxels 0.281, best 1% of voxels 0.584
GPT-2 layer 11: mean r 0.106, on reliable voxels 0.273, best 1% of voxels 0.572
GPT-2 layer 12: mean r 0.102, on reliable voxels 0.265, best 1% of voxels 0.562
13 models of 81,126 voxels in 244 s</code></pre>

Любой слой GPT-2 обгоняет темп слов с большим запасом. Чтобы понять, какой из них лучше всех и насколько это хорошо, нарисуем все слои вместе с двумя точками отсчёта. Первая — та же сеть со случайными весами, не обученная ни на одном тексте.

Вторая называется English1000. Это векторы слов из работы 2016 года, в которой Хут с коллегами построили семантические карты коры, и каждое слово в них описано тем, как часто оно встречается рядом с 985 распространёнными английскими словами<sup class="cite">[<a href="#ref-18" id="cite-19" data-ref="18" aria-label="Источник 18: Huth, A. G., de Heer, W. A., Griffiths, T. L., Theunissen, F. E., &amp; Gallant, J. L. (2016). Natural speech reveals the semantic maps that tile human cerebral cortex. Nature, 532, 453–458.">18</a>]</sup>.

```python
torch.manual_seed(SEED)
random_gpt2 = GPT2Model(GPT2Config()).to(device).eval()  # the architecture, never trained
UNTRAINED = [0, 2, 4, 6, 8, 10, 12]  # every second layer is enough to see the shape
untrained = features("gpt2-untrained", UNTRAINED, model=random_gpt2)
for layer in untrained:
    report(f"untrained layer {layer}", fit(untrained[layer]))
del random_gpt2, untrained
```

<pre class="tfs-printed" markdown="0"><code>untrained layer 0: mean r 0.067, on reliable voxels 0.163, best 1% of voxels 0.468
untrained layer 2: mean r 0.074, on reliable voxels 0.156, best 1% of voxels 0.493
untrained layer 4: mean r 0.073, on reliable voxels 0.152, best 1% of voxels 0.502
untrained layer 6: mean r 0.074, on reliable voxels 0.148, best 1% of voxels 0.502
untrained layer 8: mean r 0.074, on reliable voxels 0.142, best 1% of voxels 0.488
untrained layer 10: mean r 0.076, on reliable voxels 0.144, best 1% of voxels 0.486
untrained layer 12: mean r 0.075, on reliable voxels 0.141, best 1% of voxels 0.479</code></pre>

```python
path = fetch(f"{S3}/derivatives/english1000sm.hf5", DATA / "english1000sm.hf5")
with h5py.File(path, "r") as f:
    table_1000 = f["data"][:].T.astype(np.float32)  # (words, 985)
    vocab = {w.decode(): i for i, w in enumerate(f["vocab"][:])}
english1000 = {}
for story in stories:
    vectors = np.zeros((len(words[story]), table_1000.shape[1]), np.float32)
    for i, (_, _, w) in enumerate(words[story]):
        if w in vocab:  # a word outside the 10,470 of the vocabulary stays a zero vector
            vectors[i] = table_1000[vocab[w]]
    english1000[story] = (resampler[story] @ vectors)[TRIM]
report("English1000", fit(english1000))
```

<pre class="tfs-printed" markdown="0"><code>English1000: mean r 0.077, on reliable voxels 0.220, best 1% of voxels 0.500</code></pre>

```python
layers = list(range(13))
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(layers, [results[f"GPT-2 layer {k}"]["r"][RELIABLE].mean() for k in layers],
        color=COLORS["enc"], marker="o", label="GPT-2")
random_scores = [results[f"untrained layer {k}"]["r"][RELIABLE].mean() for k in UNTRAINED]
ax.plot(UNTRAINED, random_scores, color=COLORS["muted"], marker="o", ls="--",
        label="the same network, untrained")
baselines = [("English1000", COLORS["data"]), ("word and phoneme rate", COLORS["dec"])]
for name, color in baselines:
    ax.axhline(results[name]["r"][RELIABLE].mean(), color=color, lw=1.5, label=name)
ax.set_xticks(layers)
ax.set_xlabel("layer (0 is the embedding)")
ax.set_ylabel("mean r, reliable voxels")
ax.set_title("Which layer of GPT-2 predicts the brain best")
ax.legend(fontsize=9, ncol=2)
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/ru/output-06.png" alt="Отклик мозга лучше всего предсказывают средние слои GPT-2. Слева направо идут слои, снизу вверх растёт средняя корреляция на надёжных вокселях. Бирюзовая линия GPT-2 поднимается к средним слоям и спадает к последним; ниже лежат English1000, та же сеть без обучения и темп слов и фонем" loading="lazy">

График сообщает сразу три новости. Слой эмбеддингов, простая таблица, которая ничего не знает о контексте, уже обходит English1000. Средние слои обходят и его. А к последним кривая снова опускается: больше всего сеть похожа на кору где-то на середине своей глубины.

Шарлотта Кошто и Жан-Реми Кинг нашли то же самое у 100 человек, читавших предложения по-нидерландски: «лучшее соответствие мозгу дают средние слои»<sup class="cite">[<a href="#ref-19" id="cite-20" data-ref="19" aria-label="Источник 19: Caucheteux, C., &amp; King, J.-R. (2022). Brains and algorithms partially converge in natural language processing. Communications Biology, 5, 134.">19</a>]</sup>. Обычно это объясняют тем, что последние слои заняты угадыванием следующего токена, а в средних больше остаётся от того, о чём текст.

Удивляет необученная сеть. Она в жизни не прочла ни слова и всё-таки обходит темп слов и фонем. Даже случайные слои смешивают каждое слово с соседними, а в этой смеси есть и ритм речи, и сведения о том, какие слова повторяются.

Мартин Шримпф с коллегами видели это на 43 моделях: «необученная GPT2-xl достигает средней предсказательной силы ∼51 %, всего на ∼20 % ниже, чем у обученной сети»<sup class="cite">[<a href="#ref-20" id="cite-21" data-ref="20" aria-label="Источник 20: Schrimpf, M., Blank, I. A., Tuckute, G., et al. (2021). The neural architecture of language: integrative modeling converges on predictive processing. PNAS, 118(45), e2105646118.">20</a>]</sup>. У нас разрыв больше, и обученные слои побеждают уверенно. Чтение текстов прибавляет много, но кривая необученной сети напоминает, какая часть оценки достаётся даром.

Лучший слой выбран по валидационным рассказам, так что тестовый по-прежнему ничего не решает.

```python
scores = {k: results[f"GPT-2 layer {k}"]["r_val"][RELIABLE].mean() for k in layers}
BEST = max(scores, key=scores.get)  # chosen on validation stories, never on the test one
best_fit = fit(gpt2[BEST], keep_prediction=True)
report(f"GPT-2 layer {BEST}", best_fit)
cortex_map(best_fit["r"], f"GPT-2's layer {BEST} predicts most of the cortex a story moves",
           0.05, 0.5, COLORS["att"], "prediction r on the test story")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>GPT-2 layer 8: mean r 0.113, on reliable voxels 0.282, best 1% of voxels 0.587</code></pre>

<img class="tfs-output" src="/assets/posts/cog/01/ru/output-07.png" alt="Восьмой слой GPT-2 предсказывает немалую часть коры, которую затрагивает рассказ. На плоских картах корреляция предсказания с откликом на тестовый рассказ высока вокруг слуховой коры, вдоль височной доли, в теменной коре и в лобной доле обоих полушарий" loading="lazy">

Темп слов зажигал одну слуховую кору. GPT-2 предсказывает немалую часть всего, что на карте потолка откликалось на рассказ: вокруг слуховой коры, вдоль височной доли, в теменной коре и в лобной доле, причём в обоих полушариях. Это и есть владения языка и смысла, которые множество лабораторий нанесло на карту совсем другими методами.

```python
low_r = results["word and phoneme rate"]["r"]
candidates = np.nonzero(RELIABLE)[0]
auditory = candidates[np.argmax(low_r[candidates])]  # where word rate alone does best
semantic = candidates[np.argmax(best_fit["r"][candidates] - low_r[candidates])]
fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
for ax, voxel, name in [(axes[0], auditory, "a voxel word rate predicts well"),
                        (axes[1], semantic, "a voxel only GPT-2 predicts")]:
    ax.plot(seconds, zscore(test_mean[:, voxel]), color=COLORS["dec"], lw=1.6,
            label="measured")
    ax.plot(seconds, zscore(best_fit["prediction"][:, voxel]), color=COLORS["enc"], lw=1.6,
            label="GPT-2's prediction")
    ax.set_title(f"{name}: r = {best_fit['r'][voxel]:.2f}, ceiling {ceiling[voxel]:.2f}")
axes[0].legend(loc="upper right", ncol=2)
axes[1].set_xlabel("seconds into the test story")
plt.tight_layout()
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/ru/output-08.png" alt="Один воксель живёт ритмом речи, другой содержанием рассказа. Красная линия показывает измеренный отклик на тестовый рассказ, бирюзовая предсказание GPT-2. Вверху воксель, которому хватает темпа слов, r = 0,71 при потолке 0,94; внизу воксель, который удаётся только GPT-2, r = 0,54 при потолке 0,73" loading="lazy">

Вот два вокселя с этой карты. Первый лучше всех надёжных вокселей предсказывается по темпу речи. Его дело — звучание слов, и GPT-2 следует за ним почти вплотную.

На втором GPT-2 выигрывает у темпа больше всего. Темпу сказать о нём было почти нечего, а за предсказанием модели отклик следует послушно. Чем-то в содержании рассказа этот воксель и живёт.

```python
fig, ax = plt.subplots(figsize=(5.4, 4.6))
ax.hexbin(ceiling, best_fit["r"], gridsize=60, bins="log", mincnt=1,
          cmap=course_colormap(COLORS["att"]))
ax.plot([0, 1], [0, 1], color=COLORS["muted"], lw=1, ls="--")
ax.set_xlim(0, 1)
ax.set_ylim(-0.2, 1)
ax.set_xlabel("noise ceiling")
ax.set_ylabel("GPT-2's r on the test story")
ax.set_title("How close the model gets to the ceiling")
plt.show()
share = (best_fit["r"][RELIABLE] ** 2).sum() / (ceiling[RELIABLE] ** 2).sum()
print(f"explainable variance of the reliable voxels that GPT-2 explains: {share:.0%}")
```

<img class="tfs-output" src="/assets/posts/cog/01/ru/output-09.png" alt="Как близко GPT-2 подбирается к потолку шума. Слева направо растёт потолок шума, снизу вверх корреляция предсказаний GPT-2 на тестовом рассказе, и чем темнее шестиугольник, тем больше в нём вокселей; пунктирная диагональ отмечает, где модель сравнялась бы с потолком" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>explainable variance of the reliable voxels that GPT-2 explains: 27%</code></pre>

Цвет шестиугольника показывает, сколько в нём вокселей. Из надёжных над диагональю не поднимается почти ни один, как и положено. Слева, где потолок низок, её перескакивают многие, потому что там и сам потолок, и r измерены неточно. Ближе всего к диагонали модель подходит в лучших вокселях. Напечатанная доля посчитана по всем надёжным вокселям: вот сколько дисперсии, доступной там идеальной модели рассказа, объясняет один слой самой маленькой GPT-2.

## 8. Какая часть оценки держится на ритме речи
{: id="8-how-much-of-the-score-is-the-rate-of-words"}

Радоваться высокой корреляции рано, её ждёт ещё одна проверка. Эбрахим Фегхи с коллегами взяли популярный набор предложений и нашли, что предсказания GPT2-XL на нём по большей части объясняются длиной предложения, его местом в отрывке и простыми векторами слов<sup class="cite">[<a href="#ref-16" id="cite-22" data-ref="16" aria-label="Источник 16: Feghhi, E., Hadidi, N., Song, B., Blank, I. A., &amp; Kao, J. C. (2024). What are large language models mapping to in the brain? A case against over-reliance on brain scores. arXiv.">16</a>]</sup>.

У наших рассказов свои незатейливые признаки, и первый среди них — темп речи, который отчасти записан и в векторах GPT-2.

Проверка называется **разложением дисперсии** (variance partitioning). Подгоним одну модель по темпу, другую по GPT-2 и третью по тому и другому вместе. Всё, что совместная модель объясняет сверх темпа, запишем на счёт одной GPT-2:

$$R^2_{\text{только GPT-2}} = R^2_{\text{вместе}} - R^2_{\text{темп}}$$

```python
joint = {s: np.hstack([gpt2[BEST][s], low_level[s]]) for s in stories}
report("GPT-2 and the rates together", fit(joint))
del joint


def r2(name):  # signed: a model worse than a constant gets a negative share
    r = results[name]["r"]
    return np.sign(r) * r ** 2


unique = r2("GPT-2 and the rates together") - r2("word and phoneme rate")
both = r2("GPT-2 and the rates together")
shared = r2("word and phoneme rate") + r2(f"GPT-2 layer {BEST}") - both
print(f"reliable voxels, variance explained only by GPT-2: {unique[RELIABLE].mean():.3f}")
print(f"reliable voxels, variance the rates and GPT-2 share: {shared[RELIABLE].mean():.3f}")
cortex_map(unique, "What GPT-2 explains beyond the rate of words and phonemes", 0.0, 0.2,
           COLORS["att"], "unique R², test story")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>GPT-2 and the rates together: mean r 0.113, on reliable voxels 0.282, best 1% of voxels 0.589
reliable voxels, variance explained only by GPT-2: 0.075
reliable voxels, variance the rates and GPT-2 share: 0.027</code></pre>

<img class="tfs-output" src="/assets/posts/cog/01/ru/output-10.png" alt="Что GPT-2 объясняет сверх темпа слов и фонем. На плоских картах чем фиолетовее место, тем больше доля дисперсии, которую объясняет только GPT-2: внутри слуховой коры (AC) она мала, а вокруг неё, в теменной коре и возле зоны Брока, велика" loading="lazy">

Общей у темпа и GPT-2 оказалась лишь малая часть дисперсии. То, что GPT-2 объясняет в надёжных вокселях сама, без помощи темпа, почти втрое больше.

На карте эта часть лежит вокруг слуховой коры: вдоль височной доли, в теменной коре и в лобной доле возле зоны Брока. Внутри слуховой коры почти всю работу уже сделал темп.

Значит, на наших данных темп речи отвечает лишь за небольшую часть оценки GPT-2. Говорить так можно только об этих рассказах и об этом слушателе. На предложениях, которые изучал Фегхи, ответ вышел противоположным, поэтому такая проверка нужна в каждой работе.

## 9. Чем дальше от уха, тем нужнее контекст
{: id="9-longer-context-helps-the-regions-further-from-the-ear"}

Вектор слова в GPT-2 зависит от слов, которые были до него. Сколько из них важно для мозга?

Дадим каждому слову ровно $$n$$ слов контекста, от 1 до 64 (само слово входит в счёт), и для этого запустим GPT-2 на каждом слове отдельно. Самый длинный контекст, пару сотен слов, у нас уже есть, его давало скользящее окно. Слой берём тот же, лучший.

География контекста в мозге известна. Юлия Лернер с коллегами давали людям слушать рассказ, в котором перемешали слова, предложения или абзацы. Ответы ранней слуховой коры (A1+), пишут они, «определялись главным образом тем, что звучало в это самое мгновение», а теменные и лобные области «надёжно отвечали, только когда целые абзацы шли в осмысленном порядке»<sup class="cite">[<a href="#ref-21" id="cite-23" data-ref="21" aria-label="Источник 21: Lerner, Y., Honey, C. J., Silbert, L. J., &amp; Hasson, U. (2011). Topographic mapping of a hierarchy of temporal receptive windows using a narrated story. Journal of Neuroscience, 31(8), 2906–2915.">21</a>]</sup>.

Шаили Джайн и Хут увидели то же самое с контекстом языковой модели: «воксели в языковых областях низкого уровня (AC) предпочитают короткий контекст, а в областях высокого уровня длинный»<sup class="cite">[<a href="#ref-22" id="cite-24" data-ref="22" aria-label="Источник 22: Jain, S., &amp; Huth, A. G. (2018). Incorporating context into language encoding models for fMRI. NeurIPS 2018.">22</a>]</sup>.

```python
def window_states(model, tokenizer, story, layer, n_words, batch=512):
    pieces = []
    for _, _, w in words[story]:
        pieces.append(tokenizer(" " + w, add_special_tokens=False).input_ids)
    sequences = []
    for i in range(len(pieces)):
        sequence = [tokenizer.bos_token_id]
        for j in range(max(0, i - n_words + 1), i + 1):  # the word and the n - 1 before it
            sequence += pieces[j]
        sequences.append(sequence)
    states = np.zeros((len(sequences), model.config.hidden_size), np.float32)
    for b in range(0, len(sequences), batch):
        group = sequences[b:b + batch]
        inputs, mask = batch_of(group)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device == "cuda"):
            hidden = model(input_ids=inputs, attention_mask=mask, output_hidden_states=True)
        for j, sequence in enumerate(group):
            last = hidden.hidden_states[layer][j, len(sequence) - 1]  # the word's end
            states[b + j] = last.float().cpu().numpy()
    return states


model = AutoModel.from_pretrained("gpt2").to(device).eval()
CONTEXTS = [1, 4, 16, 64] if not SMOKE else [1, 4]
for n_words in CONTEXTS:
    context = {s: (resampler[s] @ window_states(model, tokenizer, s, BEST, n_words))[TRIM]
               for s in stories}
    report(f"context of {n_words} words", fit(context))
del model, context
```

<pre class="tfs-printed" markdown="0"><code>context of 1 words: mean r 0.082, on reliable voxels 0.230, best 1% of voxels 0.536
context of 4 words: mean r 0.091, on reliable voxels 0.250, best 1% of voxels 0.537
context of 16 words: mean r 0.098, on reliable voxels 0.262, best 1% of voxels 0.545
context of 64 words: mean r 0.102, on reliable voxels 0.269, best 1% of voxels 0.561</code></pre>

```python
names = [f"context of {n} words" for n in CONTEXTS] + [f"GPT-2 layer {BEST}"]
labels = [str(n) for n in CONTEXTS] + ["≥ 256"]
by_context = np.stack([results[name]["r"] for name in names])  # (contexts, voxels)
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.plot(range(len(names)), by_context[:, RELIABLE].mean(1), color=COLORS["enc"], marker="o")
ax.set_xticks(range(len(names)), labels)
ax.set_xlabel("words of context GPT-2 sees, ≥ 256 tokens for the sliding window")
ax.set_ylabel("mean r, reliable voxels")
ax.set_title("More context, better predictions")
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/ru/output-11.png" alt="Чем больше контекста, тем лучше предсказания. Слева направо растёт число слов контекста, которые видит GPT-2, от одного до 64, а последняя точка соответствует скользящему окну от 256 токенов; снизу вверх растёт средняя корреляция на надёжных вокселях, и кривая поднимается от точки к точке" loading="lazy">

Каждая прибавка контекста идёт на пользу: четыре слова лучше одного, шестнадцать лучше четырёх, шестьдесят четыре лучше шестнадцати, а скользящее окно, где позади каждого слова ещё пара сотен, обходит их все. У Джайн и Хута сеть LSTM переставала улучшаться после 10–15 слов контекста.

GPT-2 прибавляет и намного дальше. В ответах мозга всё ещё есть сведения о словах, услышанных минуту назад и раньше, и модель, которая эти слова помнит, предсказывает их точнее.

## 10. Больше модель или больше часов
{: id="10-bigger-models-and-more-hours-of-data"}

Остались две ручки: размер модели и количество данных. Ричард Антонелло, Адитья Вайдья и Хут покрутили обе на тех слушателях из этого набора, которых записывали дольше всего.

При переходе от 125 млн параметров к 30 млрд качество кодирования выросло примерно на 15 %, около 4,4 % на каждое десятикратное увеличение, а за 30 млрд кривая вышла на плато. Данные оказались куда щедрее: каждое десятикратное увеличение числа обучающих рассказов поднимало качество на 122 %<sup class="cite">[<a href="#ref-23" id="cite-25" data-ref="23" aria-label="Источник 23: Antonello, R., Vaidya, A., &amp; Huth, A. G. (2023). Scaling laws for language encoding models in fMRI. NeurIPS 2023.">23</a>]</sup>.

Наш бюджет — бесплатная T4, поэтому самой большой моделью будет GPT-2 XL с 1,5 млрд параметров. У каждой модели крупнее первой мы возьмём по два слоя, на половине и на двух третях глубины, там, где у маленькой лежат лучшие.

За поколение, которое пришло после GPT-2, выступит модель 2024 года Qwen2.5 с половиной миллиарда параметров.

Чтобы всё это поместилось на T4 и посчиталось за разумное время, модели GPT-2 работают в 16-битных числах, а Qwen2.5 в 32-битных.

```python
# two layers per model, at a half and two thirds of its depth, where GPT-2's best layers lie
SIZES = {"gpt2": (124e6, None), "gpt2-medium": (355e6, [12, 16]),
         "gpt2-large": (774e6, [18, 24]), "gpt2-xl": (1558e6, [24, 32]),
         "Qwen/Qwen2.5-0.5B": (494e6, [12, 16])}
best_by_size = {"gpt2": results[f"GPT-2 layer {BEST}"]["r"][RELIABLE].mean()}
for name, (_, chosen) in SIZES.items():
    if chosen is None or SMOKE:
        continue
    start = time.time()
    model_features = features(name, chosen, half=name.startswith("gpt2"))  # Qwen: float32
    for layer in chosen:
        report(f"{name} layer {layer}", fit(model_features[layer]))
    tried = [results[f"{name} layer {k}"]["r"][RELIABLE].mean() for k in chosen]
    best_by_size[name] = max(tried)
    print(f"{name}: {time.time() - start:.0f} s")
    del model_features
    shutil.rmtree(Path.home() / ".cache" / "huggingface" / "hub", ignore_errors=True)
```

<pre class="tfs-printed" markdown="0"><code>gpt2-medium layer 12: mean r 0.118, on reliable voxels 0.290, best 1% of voxels 0.588
gpt2-medium layer 16: mean r 0.120, on reliable voxels 0.297, best 1% of voxels 0.597
gpt2-medium: 92 s
gpt2-large layer 18: mean r 0.131, on reliable voxels 0.303, best 1% of voxels 0.605
gpt2-large layer 24: mean r 0.128, on reliable voxels 0.303, best 1% of voxels 0.600
gpt2-large: 140 s
gpt2-xl layer 24: mean r 0.124, on reliable voxels 0.303, best 1% of voxels 0.606
gpt2-xl layer 32: mean r 0.119, on reliable voxels 0.298, best 1% of voxels 0.602
gpt2-xl: 213 s
Qwen/Qwen2.5-0.5B layer 12: mean r 0.117, on reliable voxels 0.293, best 1% of voxels 0.596
Qwen/Qwen2.5-0.5B layer 16: mean r 0.117, on reliable voxels 0.296, best 1% of voxels 0.591
Qwen/Qwen2.5-0.5B: 174 s</code></pre>

```python
fig, ax = plt.subplots(figsize=(6.5, 3.4))
gpt2_family = [n for n in ["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"]
               if n in best_by_size]
ax.plot([SIZES[n][0] for n in gpt2_family], [best_by_size[n] for n in gpt2_family],
        color=COLORS["enc"], marker="o", label="GPT-2, best of the layers tried")
for name in best_by_size:
    if name.startswith("Qwen"):
        ax.plot(SIZES[name][0], best_by_size[name], color=COLORS["att"], marker="D", ls="",
                label="Qwen2.5-0.5B, trained in 2024")
ax.set_xscale("log")
ax.set_xlabel("parameters")
ax.set_ylabel("mean r, reliable voxels")
ax.set_title("Bigger language models predict the brain a little better")
ax.legend(fontsize=9)
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/ru/output-12.png" alt="Языковые модели покрупнее предсказывают отклик мозга чуть лучше. Слева направо растёт число параметров, снизу вверх средняя корреляция на надёжных вокселях. У GPT-2 она растёт от самой маленькой версии до Large, а XL уже ничего не прибавляет; фиолетовый ромб показывает Qwen2.5-0.5B, и он стоит чуть ниже кривой" loading="lazy">

Модель в двенадцать раз крупнее предсказывает отклик мозга чуть лучше, а между GPT-2 Large и XL рост прекращается. Qwen2.5 прочла куда больше текста, но оказалась примерно там же, где была бы GPT-2 её размера. Выигрыш настоящий, но скромный, и сходится с теми несколькими процентами на десятикратное увеличение, которые получил Антонелло.

Другая ручка отвечает за данные. Признаки те же, от самой маленькой GPT-2, штрафы те же, а обучающие наборы растут от 5 рассказов до 73, взятых наугад из тех, что не ушли ни на валидацию, ни на проверку.

```python
pool = [s for s in train if s not in VALIDATION]
order = list(np.random.default_rng(SEED).permutation(pool))
amounts = [5, 10, 20, 40, len(pool)] if not SMOKE else [2]
by_amount = []
for k in amounts:
    result = fit(gpt2[BEST], only=order[:k])
    hours_used = np.isin(row_story, order[:k]).sum() * TR / 3600
    by_amount.append((hours_used, result["r"][RELIABLE].mean()))
    print(f"{k} stories, {hours_used:.1f} h: r, reliable voxels {by_amount[-1][1]:.3f}")
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.plot(*zip(*by_amount), color=COLORS["enc"], marker="o")
ax.set_xscale("log")
ax.set_xlabel("hours of one person's fMRI in training")
ax.set_ylabel("mean r, reliable voxels")
ax.set_title("Every doubling of the data still helps")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>5 stories, 1.1 h: r, reliable voxels 0.205
10 stories, 2.0 h: r, reliable voxels 0.229
20 stories, 3.8 h: r, reliable voxels 0.255
40 stories, 7.3 h: r, reliable voxels 0.262
73 stories, 13.7 h: r, reliable voxels 0.279</code></pre>

<img class="tfs-output" src="/assets/posts/cog/01/ru/output-13.png" alt="Каждое удвоение данных всё ещё помогает. Слева направо растёт число часов фМРТ одного человека в обучающих данных, снизу вверх средняя корреляция на надёжных вокселях; кривая поднимается до самого правого края" loading="lazy">

Круче этой кривой в уроке нет. Каждое удвоение часов фМРТ одного человека по-прежнему поднимало оценку, и кривая хоть и гнётся, но не останавливается. Тринадцатикратный рост данных помог модели в несколько раз сильнее, чем двенадцатикратный рост числа параметров.

<div class="callout" markdown="1">
<p class="callout-label">Для психологов</p>

Модель кодирования подогнана к одному-единственному мозгу. Декодеру Тана и его коллег понадобилось около шестнадцати часов на человека, а с чужим мозгом он едва обходил случайное угадывание. Глядя на кривую выше, легко понять, почему в этой области всё дольше записывают одних и тех же немногих людей, вместо того чтобы записывать многих понемногу.
</div>

## 11. Какие двадцать секунд звучали в наушниках
{: id="11-which-twenty-seconds-of-the-story-were-they-hearing"}

Вернёмся к вопросу, с которого начали. Разрежем тестовый рассказ на отрывки по 10 или по 20 секунд.

Измеренный отклик на каждый отрывок сравним с откликами, которые модель предсказывает для всех отрывков, и выберем самый похожий. Вероятность угадать случайно равна единице, делённой на число отрывков.

Чтобы игра была честной, соблюдём два условия. Воксели возьмём те 5000, которые лучше всего предсказаны на валидационных рассказах, так что тестовый и здесь ничего не выбирает. А запись мозга будет либо усреднённой по десяти прослушиваниям, либо сделанной за одно-единственное: больше настоящему декодеру не достанется никогда.

```python
chosen = np.argsort(-best_fit["r_val"])[:5000]  # picked on validation stories, not the test


def pieces(x, length):
    n = len(x) // length
    cut = x[:n * length, chosen]
    return [cut[k * length:(k + 1) * length].ravel() for k in range(n)]


def identify(measured, predicted, length):  # every heard piece against every predicted one
    heard, guessed = pieces(measured, length), pieces(predicted, length)
    similarity = np.zeros((len(heard), len(guessed)))
    for i in range(len(heard)):
        for j in range(len(guessed)):
            similarity[i, j] = np.corrcoef(heard[i], guessed[j])[0, 1]
    accuracy = (similarity.argmax(1) == np.arange(len(heard))).mean()
    return similarity, accuracy


rates_fit = fit(low_level, keep_prediction=True)
single = test_repeats[0].astype(np.float32)  # the first listening only
rows = []
for length in [5, 10]:  # 10 and 20 seconds
    n = len(test_mean) // length
    row = {"piece": f"{length * TR:.0f} s", "candidates": n, "chance": f"{1 / n:.1%}"}
    for name, model_fit in [("rates", rates_fit), ("GPT-2", best_fit)]:
        for heard, response in [("one listening", single), ("ten", test_mean)]:
            _, accuracy = identify(response, model_fit["prediction"], length)
            row[f"{name}, {heard}"] = f"{accuracy:.0%}"
    rows.append(row)
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">piece</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">candidates</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">chance</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">rates, one listening</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">rates, ten</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">GPT-2, one listening</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">GPT-2, ten</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">10 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1.7%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">29%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">38%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">79%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">81%</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">20 s</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">3.4%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">55%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">69%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">97%</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">97%</td></tr></tbody></table></div>

```python
similarity, accuracy = identify(single, best_fit["prediction"], 10)
fig, ax = plt.subplots(figsize=(5.4, 4.8))
ax.imshow(similarity, cmap=course_colormap(COLORS["att"]))
ax.scatter(similarity.argmax(1), range(len(similarity)), s=14, color=COLORS["dec"],
           label="the model's choice")
ax.set_xlabel("predicted piece")
ax.set_ylabel("piece the person heard")
ax.set_title(f"One listening, 20-second pieces: {accuracy:.0%} found")
ax.grid(False)
ax.legend(loc="lower left", fontsize=8)
plt.show()
```

<img class="tfs-output" src="/assets/posts/cog/01/ru/output-14.png" alt="С одного прослушивания модель опознаёт почти все отрывки по 20 секунд. Сверху вниз идут отрывки, которые слышал человек, слева направо предсказанные; красная точка отмечает выбор модели. Все точки стоят на диагонали, кроме одной в последней строке, и это 97 % верных ответов" loading="lazy">

По одному прослушиванию предсказания GPT-2 почти всегда находят нужные двадцать секунд среди 29 отрывков. Нужные десять секунд среди 58 находятся в большинстве случаев.

Темп речи тоже намного обходит случайность, ведь рисунок темпа у каждого места рассказа свой, как отпечаток пальца. Но на коротких отрывках GPT-2 оставляет его далеко позади. Усреднение десяти прослушиваний ей почти не помогает: в одном уже есть большая часть того, чем модель способна воспользоваться.

Впрочем, это лишь опознание, выбор среди отрывков, известных заранее. Записать услышанное словами гораздо труднее, и декодеру Тана приходилось самому сочинять кандидатов. Но обе задачи держатся на модели кодирования, подогнанной по шестнадцати часам одного человека, потому и опыты с приватностью закончились так, как закончились.

<div class="callout" markdown="1">
<p class="callout-label">Приватность</p>

Без содействия самого человека метод не работает. Нужны многие часы, которые он пролежит неподвижно, слушая рассказы, подгоняется модель к одному его мозгу, а в опытах Тана слушателю стоило начать про себя перечислять животных, и от расшифровки почти ничего не оставалось. Но запомнить надо оговорку самих авторов.
</div>

<blockquote class="pull" markdown="1">
…дальнейшие разработки, возможно, позволят декодерам обойти эти требования.

<cite>Тан и др., 2023</cite>
</blockquote>

## Что этот урок добавляет к карте ума
{: id="what-this-lesson-adds-to-the-map-of-the-mind"}

Каждый урок курса заканчивается одной и той же карточкой: какое утверждение мы проверяли, что говорит за него и против и насколько оно устояло. На этот раз проверяли, хорошо ли языковые модели моделируют языковую систему мозга.

Доводы «за» сильны, и теперь они воспроизведены у вас на экране. Сеть учили только предсказывать следующее слово, а по её признакам предсказывается отклик немалой части коры, занятой рассказом, и гораздо лучше, чем по темпу слов или по классическим векторам слов. Этих признаков хватает и на то, чтобы узнать, какое место нового рассказа слышал человек.

Модели покрупнее и поновее справляются чуть лучше, чего и следовало ждать, если сходство настоящее.

Доводы «против» ничуть не менее осязаемы. Изрядную долю оценки набирает сеть со случайными весами. Часть того, что предсказывает GPT-2, предсказал бы и темп речи.

Каждая модель подогнана к одному человеку, по многим часам его записей. И хорошая подгонка ничего не говорит о том, *как* мозг вычисляет то, что вычисляет: две системы могут предсказывать выходы друг друга и быть устроены совершенно по-разному.

Сегодняшний ИИ получает здесь отметку *отчасти*. Языковые модели улавливают многое из того, на что отвечает языковая кора. Многое ли они улавливают в том, как она это делает, мы пока не знаем.

<div class="callout" markdown="1">
<p class="callout-label">Для философов</p>

Модель кодирования проверяет гипотезу о том, какие сведения несёт воксель. Если его отклик предсказывает лучший слой GPT-2, значит, в вокселе есть сведения, которые есть и в признаках GPT-2. А как воксель их вычисляет, надо выяснять отдельно: термометр отлично предсказывает продажи мороженого, но об аппетите не знает ничего.
</div>

На карте ума закрашена первая клетка.

<img class="tfs-figure tfs-light" src="/assets/posts/cog/01/ru/mind-map-light.png" width="760" alt="Карта ума после первого урока. На ней шесть частей и 21 клетка: мозг и модель; зрение и внимание; память и знание; учиться, выбирать, делать; язык и интеллект; чужой ум, своя жизнь. Пока раскрашена одна, «язык в коре», с отметкой «отчасти»: сегодняшние языковые модели улавливают многое из того, на что отвечает языковая кора" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/cog/01/ru/mind-map-dark.png" width="760" alt="Карта ума после первого урока. На ней шесть частей и 21 клетка: мозг и модель; зрение и внимание; память и знание; учиться, выбирать, делать; язык и интеллект; чужой ум, своя жизнь. Пока раскрашена одна, «язык в коре», с отметкой «отчасти»: сегодняшние языковые модели улавливают многое из того, на что отвечает языковая кора" loading="lazy">

В следующем уроке мы заглянем внутрь толпы, которая населяет один воксель. Окажется, что один-единственный нейрон коры считает как небольшая глубокая сеть, а мозг учится и без точных градиентов, которых требует обратное распространение ошибки. Как это сходит ему с рук, мы и разберём.

## Источники
{: id="references"}

1. {:#ref-1} Tang, J., LeBel, A., Jain, S., & Huth, A. G. (2023). [Semantic reconstruction of continuous language from non-invasive brain recordings](https://doi.org/10.1038/s41593-023-01304-9). *Nature Neuroscience*, 26, 858–866. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Naselaris, T., Kay, K. N., Nishimoto, S., & Gallant, J. L. (2011). [Encoding and decoding in fMRI](https://doi.org/10.1016/j.neuroimage.2010.07.073). *NeuroImage*, 56(2), 400–410. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Kay, K. N., Naselaris, T., Prenger, R. J., & Gallant, J. L. (2008). [Identifying natural images from human brain activity](https://doi.org/10.1038/nature06713). *Nature*, 452, 352–355. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} LeBel, A., Wagner, L., Jain, S., et al. (2023). [A natural language fMRI dataset for voxelwise encoding models](https://doi.org/10.1038/s41597-023-02437-z). *Scientific Data*, 10, 555. Данные: [OpenNeuro ds003020](https://openneuro.org/datasets/ds003020), CC0; код: [HuthLab/deep-fMRI-dataset](https://github.com/HuthLab/deep-fMRI-dataset), MIT. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Ogawa, S., Lee, T. M., Kay, A. R., & Tank, D. W. (1990). [Brain magnetic resonance imaging with contrast dependent on blood oxygenation](https://doi.org/10.1073/pnas.87.24.9868). *PNAS*, 87(24), 9868–9872. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Kwong, K. K., Belliveau, J. W., Chesler, D. A., et al. (1992). [Dynamic magnetic resonance imaging of human brain activity during primary sensory stimulation](https://doi.org/10.1073/pnas.89.12.5675). *PNAS*, 89(12), 5675–5679. <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Ogawa, S., Tank, D. W., Menon, R., et al. (1992). [Intrinsic signal changes accompanying sensory stimulation: functional brain mapping with magnetic resonance imaging](https://doi.org/10.1073/pnas.89.13.5951). *PNAS*, 89(13), 5951–5955. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Bandettini, P. A., Wong, E. C., Hinks, R. S., Tikofsky, R. S., & Hyde, J. S. (1992). [Time course EPI of human brain function during task activation](https://doi.org/10.1002/mrm.1910250220). *Magnetic Resonance in Medicine*, 25(2), 390–397. <a class="ref-back" href="#cite-9" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Polimeni, J. R., & Lewis, L. D. (2021). [Imaging faster neural dynamics with fast fMRI: a need for updated models of the hemodynamic response](https://doi.org/10.1016/j.pneurobio.2021.102174). *Progress in Neurobiology*, 207, 102174. <a class="ref-back" href="#cite-10" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} Buxton, R. B. (2013). [The physics of functional magnetic resonance imaging (fMRI)](https://doi.org/10.1088/0034-4885/76/9/096601). *Reports on Progress in Physics*, 76, 096601. <a class="ref-back" href="#cite-11" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} Logothetis, N. K. (2008). [What we can do and what we cannot do with fMRI](https://doi.org/10.1038/nature06976). *Nature*, 453, 869–878. <a class="ref-back" href="#cite-12" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Spearman, C. (1910). [Correlation calculated from faulty data](https://doi.org/10.1111/j.2044-8295.1910.tb00206.x). *British Journal of Psychology*, 3(3), 271–295. <a class="ref-back" href="#cite-13" aria-label="Вернуться к тексту">&#8617;</a>
13. {:#ref-13} Brown, W. (1910). [Some experimental results in the correlation of mental abilities](https://doi.org/10.1111/j.2044-8295.1910.tb00207.x). *British Journal of Psychology*, 3(3), 296–322. <a class="ref-back" href="#cite-14" aria-label="Вернуться к тексту">&#8617;</a>
14. {:#ref-14} Schoppe, O., Harper, N. S., Willmore, B. D. B., King, A. J., & Schnupp, J. W. H. (2016). [Measuring the performance of neural models](https://doi.org/10.3389/fncom.2016.00010). *Frontiers in Computational Neuroscience*, 10. <a class="ref-back" href="#cite-15" aria-label="Вернуться к тексту">&#8617;</a>
15. {:#ref-15} van Bree, S., Styrnal, M., & Hebart, M. N. (2026). [How much variance does your model explain? A clarifying note on the use of split-half reliability for computing noise ceilings](https://doi.org/10.1371/journal.pcbi.1014999). *PLOS Computational Biology*, 22(12), e1014999. <a class="ref-back" href="#cite-16" aria-label="Вернуться к тексту">&#8617;</a>
16. {:#ref-16} Feghhi, E., Hadidi, N., Song, B., Blank, I. A., & Kao, J. C. (2024). [What are large language models mapping to in the brain? A case against over-reliance on brain scores](https://arxiv.org/abs/2406.01538). *arXiv*. <a class="ref-back" href="#cite-17" aria-label="Вернуться к тексту">&#8617;</a>
17. {:#ref-17} Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). OpenAI. <a class="ref-back" href="#cite-18" aria-label="Вернуться к тексту">&#8617;</a>
18. {:#ref-18} Huth, A. G., de Heer, W. A., Griffiths, T. L., Theunissen, F. E., & Gallant, J. L. (2016). [Natural speech reveals the semantic maps that tile human cerebral cortex](https://doi.org/10.1038/nature17637). *Nature*, 532, 453–458. <a class="ref-back" href="#cite-19" aria-label="Вернуться к тексту">&#8617;</a>
19. {:#ref-19} Caucheteux, C., & King, J.-R. (2022). [Brains and algorithms partially converge in natural language processing](https://doi.org/10.1038/s42003-022-03036-1). *Communications Biology*, 5, 134. <a class="ref-back" href="#cite-20" aria-label="Вернуться к тексту">&#8617;</a>
20. {:#ref-20} Schrimpf, M., Blank, I. A., Tuckute, G., et al. (2021). [The neural architecture of language: integrative modeling converges on predictive processing](https://doi.org/10.1073/pnas.2105646118). *PNAS*, 118(45), e2105646118. <a class="ref-back" href="#cite-21" aria-label="Вернуться к тексту">&#8617;</a>
21. {:#ref-21} Lerner, Y., Honey, C. J., Silbert, L. J., & Hasson, U. (2011). [Topographic mapping of a hierarchy of temporal receptive windows using a narrated story](https://doi.org/10.1523/JNEUROSCI.3684-10.2011). *Journal of Neuroscience*, 31(8), 2906–2915. <a class="ref-back" href="#cite-23" aria-label="Вернуться к тексту">&#8617;</a>
22. {:#ref-22} Jain, S., & Huth, A. G. (2018). [Incorporating context into language encoding models for fMRI](https://doi.org/10.1101/327601). *NeurIPS 2018*. <a class="ref-back" href="#cite-24" aria-label="Вернуться к тексту">&#8617;</a>
23. {:#ref-23} Antonello, R., Vaidya, A., & Huth, A. G. (2023). [Scaling laws for language encoding models in fMRI](https://arxiv.org/abs/2305.11863). *NeurIPS 2023*. <a class="ref-back" href="#cite-25" aria-label="Вернуться к тексту">&#8617;</a>
24. {:#ref-24} Qwen Team (2024). [Qwen2.5 technical report](https://arxiv.org/abs/2412.15115). *arXiv*. Веса: [Qwen/Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B), Apache 2.0.
{: .tfs-refs}

{% endraw %}
