---
layout: post
lang: ru
permalink: /ru/blog/2026/transformers-from-scratch-07-package/
title: "Как превратить ноутбук в пакет Python"
date: 2025-11-04 16:00:00
last_updated: 2026-11-02
description: "Модель из ноутбука обзаводится командной строкой, тестами и CI и становится пакетом для кого угодно. А в карточке честно сказано, чего она не умеет"
tags: [transformers-from-scratch, python-packaging, pytest, github-actions, mlops]
categories: machine-learning
thumbnail: /assets/posts/tfs/07/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/tfs/07/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Трансформеры с нуля до продакшена</strong> · урок 7 из 10 · <a href="/teaching/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformers-from-scratch-07-package-tests-ci">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformers-from-scratch/blob/main/notebooks/colab/07_package.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformers-from-scratch">код на GitHub</a></p>

В 2019 году исследователи из Федерального университета Флуминенсе в Бразилии собрали с GitHub больше миллиона ноутбуков Jupyter и попробовали их выполнить. Из 863 878 ноутбуков, за которые вообще удалось взяться, до последней ячейки без ошибок дошли 24 %, а те же результаты, какие когда-то сохранил автор, выдали 4 %<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Pimentel, J. F., Murta, L., Braganholo, V., Freire, J. (2019). A Large-scale Study about Quality and Reproducibility of Jupyter Notebooks. MSR. 1,159,166 notebooks; 24.11% ran without errors, 4.03% reproduced.">1</a>]</sup>.

Остальные споткнулись. Одним не хватило файла, другим понадобилась версия библиотеки, которой больше нет на свете, а у третьих ячейки следовало выполнять в особом порядке, которого никто не записал.

Наши шесть уроков — тоже ноутбуки. Выполнять-то их можно: за этим следит автоматическая проверка (CI), которая прогоняет их при каждом изменении курса. Но попробуйте тем, что в них построено, *воспользоваться*.

Чтобы перевести одно-единственное предложение моделью из шестого урока, понадобятся класс модели из второго и пятого, лучевой поиск из третьего, подходящий токенизатор, подходящие настройки и ячейки, которые всё это склеивают. И выполнить их надо в правильном порядке.

Чтобы перевести файл, придётся скопировать всё это в скрипт. А когда обновится какая-нибудь библиотека и скрипт сломается, вы узнаете об этом от того, кто первым пожалуется.

(Все эти детали лежат и в пакете `tfs`, который ставят себе уроки курса, но готовым продуктом не назовёшь и его. Переключатели для опытов в нём есть все до одного, код для графиков тоже, а загрузчика, команды и описания того, что модель умеет и чего не умеет, нет.)

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/07/ru/hero-light.png" width="760" alt="Модель вместе с декодированием занимает лишь треть строк пакета perevod. Остальное приходится на API, конфиг и команду, которыми пользуются люди, на тесты, на упаковку и CI" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/07/ru/hero-dark.png" width="760" alt="Модель вместе с декодированием занимает лишь треть строк пакета perevod. Остальное приходится на API, конфиг и команду, которыми пользуются люди, на тесты, на упаковку и CI" loading="lazy">

К концу этого урока модель станет пакетом **perevod**. Установить его сможет кто угодно одной командой, а вызывать можно будет и из Python, и из терминала. При каждом изменении будут запускаться тесты, а карточка модели честно расскажет, чего модель не умеет.

На картинке пакет измерен строками кода, посчитанными по готовым файлам, и на модель с декодированием приходится меньшая их часть. То же самое, только для целых систем машинного обучения, нарисовали [Скалли с соавторами (2015)](https://proceedings.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html): модель у них — «маленький чёрный прямоугольник посередине».

**Что мы сделаем**

1. Вскроем настоящий пакет, заглянем в настоящий репозиторий с моделью и поймём, что помогает их находить и устанавливать.
2. Переселим модель в пакет с папкой src и файлом `pyproject.toml`, с конфигом, который отказывается от негодных значений, с API в две строки на Python и с командной строкой.
3. Напишем тесты четырёх видов, подсадим в код десять багов, посмотрим, какой тест какой баг поймает, и починим те тесты, которые свой баг проглядели.
4. Настроим CI на GitHub Actions, а проверку установочного файла (wheel), которую он проводит, проделаем прямо здесь, шаг за шагом.
5. Измерим, чего модель не умеет, и запишем это в её карточку.

**Что понадобится**: обычный процессор. Обучать придётся разве что игрушечную модель на двадцать слов, нужную для тестов, поэтому хватит бесплатных сеансов Kaggle без видеокарты, а квота на GPU останется нетронутой.

Ноутбук скачивает модель из шестого урока (40 МБ) и работает около получаса. Дольше всего придётся ждать в разделе 11, где весь набор тестов запускается двадцать раз подряд.

Токен [Hugging Face](https://huggingface.co) в секрете `HF_TOKEN` не обязателен. Но если он есть, а в переменной окружения `TFS_HUB_USER` записано ваше имя пользователя, последний раздел опубликует вашу собственную копию модели вместе с карточкой.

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
import ast
import json
import os
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

if importlib.util.find_spec("sacrebleu") is None:  # Kaggle has it, Colab may not
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "sacrebleu"])
import sacrebleu
```

## 1. Что на самом деле скачивает pip
{: id="1-what-an-installable-package-looks-like"}

Начнём с того, что уже работает. На четвёртом уроке вы установили sacreBLEU командой `pip install sacrebleu`, а потом набрали в терминале `sacrebleu`, и терминал вас почему-то понял. За обоими действиями стоит механизм, на который хоть раз в жизни полезно взглянуть.

То, что скачивает pip, называется **wheel**. Это zip-архив с раз и навсегда определённым устройством, а в его имени записаны название пакета, версия и платформы, на которых он работает. Вот wheel самого sacreBLEU, прямо с PyPI:

```python
SACREBLEU_VERSION = "2.5.1"
PYPI_URL = f"https://pypi.org/pypi/sacrebleu/{SACREBLEU_VERSION}/json"
with urllib.request.urlopen(PYPI_URL) as f:
    release = json.load(f)
for item in release["urls"]:
    if item["filename"].endswith(".whl"):
        wheel_url, wheel_name = item["url"], item["filename"]
wheel_path = WORK_DIR / wheel_name
urllib.request.urlretrieve(wheel_url, wheel_path)

archive = zipfile.ZipFile(wheel_path)
size = wheel_path.stat().st_size / 1000
print(wheel_name, f"{size:.0f} kB,", len(archive.namelist()), "files")
for name in archive.namelist():
    if ".dist-info/" in name:
        print(name)
```

<pre class="tfs-printed" markdown="0"><code>sacrebleu-2.5.1-py3-none-any.whl 104 kB, 41 files
sacrebleu-2.5.1.dist-info/LICENSE.txt
sacrebleu-2.5.1.dist-info/METADATA
sacrebleu-2.5.1.dist-info/WHEEL
sacrebleu-2.5.1.dist-info/entry_points.txt
sacrebleu-2.5.1.dist-info/top_level.txt
sacrebleu-2.5.1.dist-info/RECORD</code></pre>

Конец имени, `py3-none-any`, расшифровывается так: любой Python 3, никакого скомпилированного кода, любая платформа. Кроме самого кода, в архиве есть папка с файлами *о* коде. Из `METADATA` pip узнаёт, какие зависимости поставить:

```python
dist_info = next(name for name in archive.namelist() if ".dist-info/" in name).split("/")[0]
metadata = archive.read(f"{dist_info}/METADATA").decode()
for line in metadata.splitlines():
    if line.startswith(("Name:", "Version:", "Requires-Python:", "Requires-Dist:")):
        print(line)
print()
print(archive.read(f"{dist_info}/entry_points.txt").decode())
```

<pre class="tfs-printed" markdown="0"><code>Name: sacrebleu
Version: 2.5.1
Requires-Python: &gt;=3.8
Requires-Dist: portalocker
Requires-Dist: regex
Requires-Dist: tabulate&gt;=0.8.9
Requires-Dist: numpy&gt;=1.17
Requires-Dist: colorama
Requires-Dist: lxml
Requires-Dist: wheel; extra == &quot;dev&quot;
Requires-Dist: pytest; extra == &quot;dev&quot;
Requires-Dist: mypy; extra == &quot;dev&quot;
Requires-Dist: types-tabulate; extra == &quot;dev&quot;
Requires-Dist: lxml-stubs; extra == &quot;dev&quot;
Requires-Dist: setuptools; extra == &quot;dev&quot;
Requires-Dist: mecab-python3&lt;2.0.0,&gt;=1.0.9; extra == &quot;ja&quot;
Requires-Dist: ipadic&lt;2.0,&gt;=1.0; extra == &quot;ja&quot;
Requires-Dist: mecab-ko&lt;=1.0.1,&gt;=1.0.0; extra == &quot;ko&quot;
Requires-Dist: mecab-ko-dic&lt;2.0,&gt;=1.0; extra == &quot;ko&quot;

[console_scripts]
sacrebleu = sacrebleu.sacrebleu:main</code></pre>

А команда `sacrebleu` родом из `entry_points.txt`. Скрипта `sacrebleu` никто никогда не писал: pip прочёл строку `sacrebleu = sacrebleu.sacrebleu:main` и сам составил крошечную программу, которая импортирует эту функцию и вызывает её. В `RECORD` перечислены все файлы с их хешами, поэтому при удалении известно, что убирать, а при проверке видно, какой файл с тех пор изменился.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/07/ru/wheel-light.png" width="760" alt="Что лежит внутри wheel и куда это попадает при установке. В zip-архиве sacreBLEU есть файлы пакета на Python и папка dist-info с METADATA, entry_points.txt, RECORD, WHEEL и другими. pip копирует пакет в site-packages, ставит зависимости, перечисленные в METADATA, и по entry_points.txt создаёт команду sacrebleu" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/07/ru/wheel-dark.png" width="760" alt="Что лежит внутри wheel и куда это попадает при установке. В zip-архиве sacreBLEU есть файлы пакета на Python и папка dist-info с METADATA, entry_points.txt, RECORD, WHEEL и другими. pip копирует пакет в site-packages, ставит зависимости, перечисленные в METADATA, и по entry_points.txt создаёт команду sacrebleu" loading="lazy">

С моделью та же история. От одних весов толку нет, пока рядом не окажутся код, который их запустит, токенизатор и настройки. У opus-mt, за которой мы гонимся с четвёртого урока, веса, токенизатор и настройки лежат на Hugging Face Hub в одном репозитории. Сравним его с нашим:

```python
def repo_files(repo_id):
    rows = []
    for item in HfApi().model_info(repo_id, files_metadata=True).siblings:
        if not item.rfilename.startswith("."):
            rows.append({"repository": repo_id, "file": item.rfilename,
                         "kB": round(item.size / 1000)})
    return rows


rows = repo_files("Helsinki-NLP/opus-mt-en-ru")
rows += repo_files("xmarva/tfs-transformer-en-ru-tuned")
display(table(pd.DataFrame(rows)))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">repository</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">file</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">kB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Helsinki-NLP/opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">README.md</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Helsinki-NLP/opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">config.json</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Helsinki-NLP/opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">generation_config.json</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Helsinki-NLP/opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">pytorch_model.bin</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">306,992</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Helsinki-NLP/opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">rust_model.ot</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">563,075</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Helsinki-NLP/opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">source.spm</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">803</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Helsinki-NLP/opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">target.spm</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,080</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Helsinki-NLP/opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">tf_model.h5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">307,476</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Helsinki-NLP/opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">tokenizer_config.json</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Helsinki-NLP/opus-mt-en-ru</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">vocab.json</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,602</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">xmarva/tfs-transformer-en-ru-tuned</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">README.md</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">xmarva/tfs-transformer-en-ru-tuned</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">config.json</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">xmarva/tfs-transformer-en-ru-tuned</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">model.safetensors</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">38,453</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">xmarva/tfs-transformer-en-ru-tuned</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">training.json</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0</td></tr></tbody></table></div>

Для нас важны два отличия. Первое: репозиторий opus-mt самодостаточен, рядом с весами в нём лежат и файлы токенизатора, и конфиг модели, и её настройки генерации (`generation_config.json`).

Наш же токенизатор живёт в другом репозитории, а в каком, нигде не сказано. Второе отличие прячется в файлах `README.md`. На Hub такой файл служит **карточкой модели**: это страница, которую читают, прежде чем модели довериться. Вот обе:

```python
for repo_id in ["Helsinki-NLP/opus-mt-en-ru", "xmarva/tfs-transformer-en-ru-tuned"]:
    card_text = Path(hf_hub_download(repo_id, "README.md")).read_text(encoding="utf-8")
    print(f"--- {repo_id}: {len(card_text.splitlines())} lines")
    print("\n".join(card_text.splitlines()[:14]))
    print()
```

<pre class="tfs-printed" markdown="0"><code>--- Helsinki-NLP/opus-mt-en-ru: 32 lines
---
tags:
- translation
license: apache-2.0
---

### opus-mt-en-ru

* source languages: en
* target languages: ru
*  OPUS readme: [en-ru](https://github.com/Helsinki-NLP/OPUS-MT-train/blob/master/models/en-ru/README.md)

*  dataset: opus
* model: transformer-align

--- xmarva/tfs-transformer-en-ru-tuned: 14 lines
---
license: cc-by-2.0
language: [en, ru]
tags: [translation, transformer]
datasets: [xmarva/tfs-tatoeba-en-ru]
---
# A small English→Russian Transformer, tuned

Built in lesson 6 of the course &quot;Transformers: from scratch to production&quot;:
https://github.com/mlsamurai/transformers-from-scratch

- lesson 5&#x27;s model (pre-norm, RMSNorm, SwiGLU, RoPE), hyperparameters from a search
- the training hyperparameters: training.json
- best validation cross-entropy: 0.992</code></pre>

Кусок между строками `---` написан на YAML для машин. По нему Hub строит поисковые фильтры: язык, лицензия, задача.

Дальше opus-mt перечисляет обучающие данные и приводит таблицу оценок, а мы ограничились потерей на валидационных данных. Ни та ни другая карточка не говорит, для чего модель нужна и где она ошибается, хотя человек, который собрался ею пользоваться, спросит об этом первым делом. За нашу модель на эти вопросы ответит раздел 13, с числами в руках.

## 2. Что куда переезжает
{: id="2-the-plan"}

Всё, что в ноутбуках делалось вручную, получит постоянное место жительства:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/07/ru/plan-light.png" width="760" alt="Куда переезжают части ноутбуков. Модель и декодирование становятся файлами model.py и decoding.py, словари с настройками уходят в config.py, скачивание и загрузка в translator.py. Вместо выполнения ячейки появляется команда perevod, проверки assert превращаются в тесты, запуск ноутбука становится рабочим процессом CI, а три строки README вырастают в карточку модели" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/07/ru/plan-dark.png" width="760" alt="Куда переезжают части ноутбуков. Модель и декодирование становятся файлами model.py и decoding.py, словари с настройками уходят в config.py, скачивание и загрузка в translator.py. Вместо выполнения ячейки появляется команда perevod, проверки assert превращаются в тесты, запуск ноутбука становится рабочим процессом CI, а три строки README вырастают в карточку модели" loading="lazy">

Пакет мы без затей назвали **perevod**, и у этого имени есть ещё одно достоинство: на PyPI оно свободно. Лежит пакет в папке [`perevod/`](https://github.com/mlsamurai/transformers-from-scratch/tree/main/perevod) репозитория курса. Оттуда его возьмут два следующих урока, чтобы превратить в сервис и развернуть.

Ноутбук пишет все файлы пакета заново, так что прочесть можно каждый. Работать будем в папке, устроенной как репозиторий курса: пакет в `perevod/`, CI в `.github/`.

```python
REPO = WORK_DIR / "course"
shutil.rmtree(REPO, ignore_errors=True)
for folder in ["perevod/src/perevod", "perevod/tests", ".github/workflows"]:
    (REPO / folder).mkdir(parents=True)
os.chdir(REPO)


def write(path, text):
    Path(path).write_text(text.lstrip("\n"), encoding="utf-8")


print("working in", Path.cwd())
```

<pre class="tfs-printed" markdown="0"><code>working in /kaggle/working/tfs/course</code></pre>

Файлы на Python пишет команда `%%writefile`. Ячейку, которая с неё начинается, Python не выполняет: её текст уходит прямиком в файл. С ключом `-a` текст дописывается в конец, поэтому длинный модуль может приехать несколькими короткими порциями. Немногие файлы, написанные не на Python, пройдут через маленькую функцию `write` из ячейки выше.

## 3. Зачем нужна папка src
{: id="3-the-src-layout"}

Первым делом решим, где будет лежать код. В ходу две структуры. В **плоской** (flat layout) папка пакета стоит прямо в корне проекта, `perevod/perevod/`.

В **структуре с папкой src** (src layout) она спрятана на уровень глубже, `perevod/src/perevod/`. Лишняя папка смахивает на бюрократию, но заведена она затем, чтобы предотвратить один вполне определённый несчастный случай.

Модули Python ищет в папках из списка `sys.path`, по порядку, и первой в этом списке стоит текущая папка.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Ловушка</p>

Запустите тесты командой `python -m pytest` из корня проекта с плоской структурой, и `import perevod` тут же наткнётся на папку с исходниками. До копии, которую установил pip, очередь не дойдёт никогда. Ваши тесты пройдут, а в пакете, который поставят пользователи, может не хватать файла, модуля или зависимости, и никто вам об этом не скажет.
</div>

В [руководстве по упаковке для Python](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/) (Python Packaging User Guide) сказано так: «структура с папкой src помогает не подхватить по ошибке ту копию кода, которая ещё в работе».

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/07/ru/import-path-light.png" width="760" alt="Какой perevod достанется тестам, решает порядок поиска. Python перебирает папки по порядку, и текущая стоит первой. При плоской структуре в ней лежит сама папка perevod/, поэтому тесты импортируют исходники и никогда не доходят до установленной копии. Со структурой src исходники спрятаны в src/, и тесты импортируют то, что поставил pip" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/07/ru/import-path-dark.png" width="760" alt="Какой perevod достанется тестам, решает порядок поиска. Python перебирает папки по порядку, и текущая стоит первой. При плоской структуре в ней лежит сама папка perevod/, поэтому тесты импортируют исходники и никогда не доходят до установленной копии. Со структурой src исходники спрятаны в src/, и тесты импортируют то, что поставил pip" loading="lazy">

Команда `python -c` первым делом заглядывает в текущую папку, которая стоит в начале `sys.path` в виде пустой строки. Команда `python -m`, которой в этом уроке запускается pytest, тоже ставит текущую папку первой:

```python
first = subprocess.run([sys.executable, "-c", "import sys; print(repr(sys.path[0]))"],
                       capture_output=True, text=True).stdout.strip()
print("sys.path[0] when Python runs a command:", first)
```

<pre class="tfs-printed" markdown="0"><code>sys.path[0] when Python runs a command: &#x27;&#x27;</code></pre>

Пустая строка и значит «текущая папка». Структура с src обойдётся нам в одну привычку: прежде чем запускать тесты, пакет надо установить, как это сделают пользователи. Так мы и поступим.

## 4. pyproject.toml, паспорт пакета
{: id="4-pyprojecttoml-what-the-package-is-and-what-it-needs"}

Один файл описывает пакет сразу всем инструментам: и pip, и сборщику, и pytest, и ruff. Формат его стандартизован: таблицу `[project]` ввёл [PEP 621](https://peps.python.org/pep-0621/), теперь её описывает [спецификация pyproject.toml](https://packaging.python.org/en/latest/specifications/pyproject-toml/). Поэтому файл остаётся одним и тем же, чем бы пакет ни собирали.

```python
write("perevod/pyproject.toml", """
[project]
name = "perevod"
version = "0.1.0"
description = "English-to-Russian translation with a small Transformer built from scratch"
readme = "README.md"
license = "MIT"
requires-python = ">=3.10"
dependencies = [
    "torch>=2.1",
    "tokenizers>=0.15",
    "huggingface_hub>=0.20",
    "safetensors>=0.4",
]

[project.optional-dependencies]
test = ["pytest>=8", "ruff>=0.6", "sacrebleu>=2.4", "pandas>=2.0", "pyarrow>=14"]

[project.scripts]
perevod = "perevod.cli:main"

[project.urls]
Source = "https://github.com/mlsamurai/transformers-from-scratch/tree/main/perevod"
Model = "https://huggingface.co/xmarva/perevod-en-ru"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.pytest.ini_options]
markers = ["slow: downloads the published model and translates real sentences"]

[tool.ruff]
line-length = 92  # what a notebook cell shows: lesson 7 writes these files in its cells
""")
```

Пройдёмся по нему таблица за таблицей.

В `[project]` лежат метаданные, которые попадут в `METADATA` внутри wheel, в тот самый файл, который мы только что читали у sacreBLEU. Строкой `requires-python` мы обещаем, с какими версиями Python пакет работает, и самую старую из них CI проверит.

У зависимостей есть нижние границы и намеренно нет верхних. Пакет perevod — библиотека, люди ставят его рядом с чужими пакетами, и жёсткое условие вроде `torch==2.5.1` не дало бы ему ужиться ни с кем, кому нужна другая версия.

С приложением, например с сервером из восьмого урока, всё наоборот: там в особом файле (lock file) закрепляют версии всего на свете, чтобы завтра оно работало так же, как сегодня.

В `[project.optional-dependencies]` записано то, что нужно только разработчикам. Ставится оно командой `pip install -e ".[test]"` из папки проекта (что значит `-e`, объяснит раздел 9). Из таблицы `[project.scripts]` получится наш собственный `entry_points.txt`, и pip создаст команду `perevod`, которая вызывает `main` из `perevod/cli.py`. Точно так же появилась на свет команда `sacrebleu`.

Таблица `[build-system]` называет инструмент, который превратит папку в wheel. У нас это hatchling, и `src/perevod` он находит сам, без подсказок. Две последние таблицы настраивают pytest и ruff, чтобы никому не приходилось держать в голове их ключи.

Остался README, который PyPI или GitHub покажет на странице пакета:

````python
write("perevod/README.md", """
# perevod

English-to-Russian translation with the small Transformer built in the course
[Transformers: from scratch to production][course]. The model and its card are on the
Hugging Face Hub: [xmarva/perevod-en-ru](https://huggingface.co/xmarva/perevod-en-ru).

```bash
REPO=https://github.com/mlsamurai/transformers-from-scratch
pip install "perevod @ git+$REPO#subdirectory=perevod"
perevod "I think, therefore I am."
perevod --beam-size 1 < sentences.txt > translations.txt
```

```python
from perevod import Translator

translator = Translator.from_pretrained()
translator(["The doctor will see you now.", "Tom is reading."])
```

The model was trained on short everyday sentences from Tatoeba. Read its model card before
trusting it with anything else.

Tests: `pip install -e ".[test]"`, then `pytest -m "not slow"` (seconds, offline) or
`pytest` (downloads the model).

[course]: https://github.com/mlsamurai/transformers-from-scratch
""")
````

## 5. Модель без лишних переключателей
{: id="5-the-model-code-cut-down-to-what-we-ship"}

Код модели взят из второго и пятого уроков. В ноутбуках у него три переключателя: архитектура 2017 года или нормализация перед подслоем (LayerNorm либо RMSNorm), ReLU или SwiGLU, синусоиды или RoPE. Всё это понадобилось для опытов пятого урока.

Пакет поставляет одну модель, а каждый оставленный переключатель открывает дорогу, на которую могут свернуть пользователи и которую обязаны проверить тесты. Поэтому в perevod осталась только архитектура опубликованной модели. Модуль похудел почти вдвое, а раздел 6 покажет баг, который прятался за переключателями.

Этот код вы уже читали, поэтому вот он в пяти ячейках, без пояснений, кроме тех, что в комментариях. Сначала вращательные позиции из пятого урока:

```python
%%writefile perevod/src/perevod/model.py
# The encoder-decoder Transformer of lessons 2 and 5, with only the design the published
# model uses: pre-norm with RMSNorm, SwiGLU, RoPE. The parameter names are the lessons', so
# lesson 6's weights load as they are.

import math

import torch
import torch.nn.functional as F
from torch import nn


def rope_angles(max_len, d_k, base=10_000):
    theta = base ** (-torch.arange(0, d_k, 2) / d_k)
    positions = torch.arange(max_len)
    return positions[:, None] * theta[None, :]


def apply_rope(x, angles):
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    even, odd = x[..., 0::2], x[..., 1::2]
    rotated = torch.empty_like(x)
    rotated[..., 0::2] = even * cos - odd * sin
    rotated[..., 1::2] = even * sin + odd * cos
    return rotated
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/src/perevod/model.py</code></pre>

```python
%%writefile -a perevod/src/perevod/model.py


class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        x32 = x.float()
        mean_square = x32.pow(2).mean(dim=-1, keepdim=True)
        normed = x32 * torch.rsqrt(mean_square + self.eps)
        return (normed * self.weight).to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        width = 8 * round(2 * d_ff / 3 / 8)  # three matrices with the weights of two
        self.w_gate = nn.Linear(d_model, width, bias=False)
        self.w_up = nn.Linear(d_model, width, bias=False)
        self.w_down = nn.Linear(width, d_model, bias=False)

    def forward(self, x):
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/model.py</code></pre>

Внимание по-прежнему считает быстрая функция PyTorch `scaled_dot_product_attention`, которую на пятом уроке мы сверили со своей. За ней идут блоки, теперь всегда с нормализацией перед подслоем:

```python
%%writefile -a perevod/src/perevod/model.py


class Attention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads, self.d_k = n_heads, d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def split_heads(self, x):
        batch, length, _ = x.shape
        return x.view(batch, length, self.n_heads, self.d_k).transpose(1, 2)

    def forward(self, x_query, x_key_value, mask, angles=None):
        q = self.split_heads(self.w_q(x_query))
        k = self.split_heads(self.w_k(x_key_value))
        v = self.split_heads(self.w_v(x_key_value))
        if angles is not None:  # RoPE in self-attention; cross-attention has no positions
            q, k = apply_rope(q, angles), apply_rope(k, angles)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        batch, _, length, _ = out.shape
        return self.w_o(out.transpose(1, 2).reshape(batch, length, -1))
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/model.py</code></pre>

```python
%%writefile -a perevod/src/perevod/model.py


class Block(nn.Module):
    def __init__(self, config, cross):
        super().__init__()
        self.self_attention = Attention(config.d_model, config.n_heads)
        self.cross_attention = Attention(config.d_model, config.n_heads) if cross else None
        self.feed_forward = SwiGLU(config.d_model, config.d_ff)
        self.norm1, self.norm2 = RMSNorm(config.d_model), RMSNorm(config.d_model)
        if cross:
            self.norm3 = RMSNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, mask, angles, memory=None, memory_mask=None):
        h = self.norm1(x)
        x = x + self.dropout(self.self_attention(h, h, mask, angles))
        if self.cross_attention is None:
            return x + self.dropout(self.feed_forward(self.norm2(x)))
        h = self.norm2(x)
        x = x + self.dropout(self.cross_attention(h, memory, memory_mask))
        return x + self.dropout(self.feed_forward(self.norm3(x)))
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/model.py</code></pre>

```python
%%writefile -a perevod/src/perevod/model.py


class Seq2Seq(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.d_model)
        d_k = config.d_model // config.n_heads
        self.register_buffer("angles", rope_angles(config.max_len, d_k))
        self.encoder = nn.ModuleList([Block(config, False) for _ in range(config.n_layers)])
        self.decoder = nn.ModuleList([Block(config, True) for _ in range(config.n_layers)])
        self.encoder_norm = RMSNorm(config.d_model)
        self.decoder_norm = RMSNorm(config.d_model)
        self.dropout = nn.Dropout(config.dropout)

    def embed(self, ids):
        return self.dropout(self.embedding(ids) * math.sqrt(self.config.d_model))

    def encode(self, src):
        mask = (src != self.config.pad_id)[:, None, None, :]
        x = self.embed(src)
        for layer in self.encoder:
            x = layer(x, mask, self.angles[: src.shape[1]])
        return self.encoder_norm(x)

    def decode(self, tgt, memory, src):
        length = tgt.shape[1]
        causal = torch.ones(length, length, dtype=torch.bool, device=tgt.device).tril()
        mask = causal[None, None] & (tgt != self.config.pad_id)[:, None, None, :]
        memory_mask = (src != self.config.pad_id)[:, None, None, :]
        x = self.embed(tgt)
        for layer in self.decoder:
            x = layer(x, mask, self.angles[:length], memory, memory_mask)
        return self.decoder_norm(x) @ self.embedding.weight.T

    def forward(self, src, tgt):
        return self.decode(tgt, self.encode(src), src)
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/model.py</code></pre>

Имена параметров мы не тронули (`w_q`, `norm1`, `encoder_norm`), ведь под этими именами хранятся веса, опубликованные в шестом уроке. Переименуйте хоть один, и `load_state_dict` откажется загружать файл.

Жадное декодирование и лучевой поиск взяты из третьего урока, работа батчами из четвёртого. Поправка одна: предложение длиннее 256 позиций модели теперь обрезается. Углы у RoPE посчитаны только для 256 позиций, и в ноутбуках предложение подлиннее обрушивало программу где-то в недрах модели. Ноутбуку упасть простительно. Пакету, который вызывают из чужого скрипта, нельзя.

```python
%%writefile perevod/src/perevod/decoding.py
# Greedy decoding and beam search of lesson 3, batched as in lesson 4, moved here from the
# course's notebooks. One change: a source longer than the model's positions is cut to fit,
# instead of failing inside the model.

import torch


def special_ids(tokenizer):
    pad_id = tokenizer.token_to_id("<pad>")
    return pad_id, tokenizer.token_to_id("<bos>"), tokenizer.token_to_id("<eos>")


def source_ids(tokenizer, sentence, limit):
    return tokenizer.encode(sentence).ids[:limit]


def pad(sequences, pad_id, device):
    longest = max(len(ids) for ids in sequences)
    batch = torch.full((len(sequences), longest), pad_id, device=device)
    for row, ids in enumerate(sequences):
        batch[row, : len(ids)] = torch.tensor(ids, device=device)
    return batch


def batches(sources, batch_size):
    # sentences in batches of similar length, so that little of a batch is padding
    order = sorted(range(len(sources)), key=lambda i: len(sources[i]))
    return [order[start : start + batch_size] for start in range(0, len(order), batch_size)]


def length_penalty(length, alpha=0.6):
    # Wu et al. (2016): ((5 + |y|) / 6) ** alpha
    return ((5 + length) / 6) ** alpha
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/src/perevod/decoding.py</code></pre>

```python
%%writefile -a perevod/src/perevod/decoding.py


@torch.inference_mode()
def greedy(model, tokenizer, sentences, max_tokens=128, batch_size=256):
    model.eval()
    device = next(model.parameters()).device
    pad_id, bos, eos = special_ids(tokenizer)
    sources = []
    for sentence in sentences:
        sources.append(source_ids(tokenizer, sentence, model.config.max_len))
    max_tokens = min(max_tokens, model.config.max_len - 1)
    translations = [None] * len(sentences)
    for indices in batches(sources, batch_size):
        src = pad([sources[i] for i in indices], pad_id, device)
        memory = model.encode(src)
        written = torch.full((len(indices), 1), bos, device=device)
        done = torch.zeros(len(indices), dtype=torch.bool, device=device)
        for _ in range(max_tokens):
            next_ids = model.decode(written, memory, src)[:, -1].argmax(dim=-1)
            next_ids[done] = pad_id  # a finished sentence only collects padding
            written = torch.cat([written, next_ids[:, None]], dim=1)
            done |= next_ids == eos
            if done.all():
                break
        for row, i in enumerate(indices):
            ids = []
            for token_id in written[row, 1:].tolist():
                if token_id in (eos, pad_id):
                    break
                ids.append(token_id)
            translations[i] = tokenizer.decode(ids)
    return translations
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/decoding.py</code></pre>

```python
%%writefile -a perevod/src/perevod/decoding.py


@torch.inference_mode()
def beam_search(model, tokenizer, sentences, beam_size=4, alpha=0.6, max_tokens=128,
                batch_size=64):
    model.eval()
    device = next(model.parameters()).device
    pad_id, bos, eos = special_ids(tokenizer)
    sources = []
    for sentence in sentences:
        sources.append(source_ids(tokenizer, sentence, model.config.max_len))
    max_tokens = min(max_tokens, model.config.max_len - 1)
    translations = [None] * len(sentences)
    for indices in batches(sources, batch_size):
        src = pad([sources[i] for i in indices], pad_id, device)
        memory = model.encode(src)
        # per sentence: a list of (tokens so far, total log-probability)
        beams = [[([bos], 0.0)] for _ in indices]
        finished = [[] for _ in indices]
        active = [True for _ in indices]

        for _ in range(max_tokens):
            rows, owners = [], []
            for k in range(len(indices)):
                if active[k]:
                    for tokens, _ in beams[k]:
                        rows.append(tokens)
                        owners.append(k)
            if not rows:
                break
            owner = torch.tensor(owners, device=device)
            tgt = torch.tensor(rows, device=device)  # all live beams have the same length
            scores = model.decode(tgt, memory[owner], src[owner])[:, -1]
            top = scores.float().log_softmax(dim=-1).topk(beam_size)
            values, ids = top.values.tolist(), top.indices.tolist()

            row = 0
            for k in range(len(indices)):
                if not active[k]:
                    continue
                candidates = []
                for tokens, total in beams[k]:
                    for log_p, token_id in zip(values[row], ids[row], strict=True):
                        candidates.append((tokens + [token_id], total + log_p))
                    row += 1
                candidates.sort(key=lambda candidate: candidate[1], reverse=True)
                beams[k] = []
                for tokens, total in candidates:
                    if tokens[-1] == eos:
                        finished[k].append((tokens, total))
                    else:
                        beams[k].append((tokens, total))
                    if len(beams[k]) == beam_size:
                        break
                if len(finished[k]) >= beam_size:
                    active[k] = False

        for k, i in enumerate(indices):

            def normalized(candidate):
                tokens, total = candidate
                return total / length_penalty(len(tokens) - 1, alpha)  # without <bos>

            best_tokens, _ = max(finished[k] or beams[k], key=normalized)
            translations[i] = tokenizer.decode(best_tokens[1:])  # decode drops <eos>
    return translations
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/decoding.py</code></pre>

## 6. Конфиг, который умеет возражать
{: id="6-a-config-that-refuses-bad-values"}

Шестой урок сохранил настройки модели в `config.json` обычным словарём, а ноутбуки строили её вызовом `Seq2Seq(**config)`. Что будет, если кто-нибудь напишет `"RoPE"` там, где код ждёт `"rope"`? Возьмём класс модели из пятого урока, веса из шестого и проверим:

```python
from safetensors.torch import load_file
from tfs import decoding as notebook_decoding
from tfs.modern import Seq2Seq as NotebookSeq2Seq
from tokenizers import Tokenizer

LESSON6 = "xmarva/tfs-transformer-en-ru-tuned"
with open(hf_hub_download(LESSON6, "config.json")) as f:
    lesson6_config = json.load(f)
weights = load_file(hf_hub_download(LESSON6, "model.safetensors"))
TOKENIZER = hf_hub_download("xmarva/tfs-bpe-en-ru-16k", "tokenizer.json")
tokenizer = Tokenizer.from_file(TOKENIZER)

typo_config = dict(lesson6_config, setup={"norm": "rms", "ffn": "swiglu", "pos": "RoPE"})
typo_model = NotebookSeq2Seq(**typo_config)
print(typo_model.load_state_dict(weights))
```

<pre class="tfs-printed" markdown="0"><code>&lt;All keys matched successfully&gt;</code></pre>

Все ключи совпали. Модель построена, веса загружены, возражений ни от кого не поступило. Пусть теперь она что-нибудь переведёт, а рядом поставим те же веса с конфигом, каким он был сохранён:

```python
notebook_model = NotebookSeq2Seq(**lesson6_config)
notebook_model.load_state_dict(weights)
probe = ["Do you dream in color?", "Mary has two brothers and a sister.",
         "We don't remember days, we remember moments."]
display(table(pd.DataFrame({
    "English": probe,
    '"pos": "rope"': notebook_decoding.beam_search(notebook_model.eval(), tokenizer, probe),
    '"pos": "RoPE"': notebook_decoding.beam_search(typo_model.eval(), tokenizer, probe),
})))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">&quot;pos&quot;: &quot;rope&quot;</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">&quot;pos&quot;: &quot;RoPE&quot;</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Do you dream in color?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты видишь сны в цвету?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Вы в цветуете? В цветужете во сне? В цветужете во сне?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Mary has two brothers and a sister.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У Мэри два брата и сестра.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У Мэри два брата и две сестры.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">We don&#x27;t remember days, we remember moments.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы не помним несколько дней, а помним мы помним.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы не помним дни, как только дни.</td></tr></tbody></table></div>

Прежде чем вращать запросы и ключи, модель из ноутбуков проверяет условие `pos == "rope"`, а для Python `"RoPE"` и `"rope"` — разные строки. Вот она и работает, понятия не имея о порядке слов. Одни переводы разваливаются, другие написаны гладко, только говорится в них совсем не то: одна сестра, например, превратилась в двух.

<p class="flow"><span>«RoPE» вместо «rope»</span><span>запросы и ключи не вращаются</span><span>порядок слов неизвестен</span><span>ошибки нет, перевод правдоподобен</span></p>

Хуже поломки не придумаешь. От самого бага мы избавились вместе с переключателями, а конфиг станет второй линией обороны. Пакет проверяет его при чтении и, если что-то не так, останавливается и объясняет, в чём дело, теми же словами, какие написал пользователь.

Замороженному датаклассу (frozen dataclass) хватает для этого нескольких строк. Он перечисляет разрешённые поля, отвергает незнакомые и проверяет значения в методе `__post_init__`, который выполняется сразу после того, как поля заполнены:

```python
%%writefile perevod/src/perevod/config.py
from dataclasses import asdict, dataclass, fields

DESIGN = {"norm": "rms", "ffn": "swiglu", "pos": "rope"}  # the one design perevod runs


def from_dict(cls, data):
    known = []
    for field in fields(cls):
        known.append(field.name)
    unknown = sorted(set(data) - set(known))
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown keys {unknown}, known are {known}")
    return cls(**data)


@dataclass(frozen=True)
class ModelConfig:
    setup: dict
    vocab_size: int
    d_model: int = 256
    n_heads: int = 4
    d_ff: int = 1024
    n_layers: int = 3
    dropout: float = 0.1
    pad_id: int = 0
    max_len: int = 256

    def __post_init__(self):
        problems = []
        if self.setup != DESIGN:
            problems.append(f"setup is {self.setup}, but perevod runs {DESIGN} only")
        if self.d_model % self.n_heads != 0:
            problems.append(f"{self.n_heads} heads don't split d_model={self.d_model}")
        elif self.d_model // self.n_heads % 2 != 0:
            problems.append("RoPE rotates pairs of numbers: d_model / n_heads must be even")
        if not 0 <= self.dropout < 1:
            problems.append(f"dropout={self.dropout} is not a probability below 1")
        if problems:
            raise ValueError("ModelConfig: " + "; ".join(problems))

    @classmethod
    def from_dict(cls, data):
        return from_dict(cls, data)

    def to_dict(self):
        return asdict(self)
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/src/perevod/config.py</code></pre>

Настройкам декодирования достанется собственный конфиг, вроде файла `generation_config.json` у Hugging Face. В нём записано, как моделью *пользоваться*, к её устройству это не относится, и менять такие настройки можно, ничего не обучая заново:

```python
%%writefile -a perevod/src/perevod/config.py
@dataclass(frozen=True)
class GenerationConfig:
    beam_size: int = 4
    alpha: float = 0.6
    max_tokens: int = 128

    def __post_init__(self):
        if self.beam_size < 1:
            raise ValueError(f"GenerationConfig: beam_size={self.beam_size} is below 1")

    @classmethod
    def from_dict(cls, data):
        return from_dict(cls, data)

    def to_dict(self):
        return asdict(self)
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/config.py</code></pre>

С `frozen=True` готовый конфиг доступен только для чтения, так что никто не подменит `n_heads` у построенной модели. Пакет ещё не установлен, но других его модулей `config.py` не импортирует, и `runpy` может выполнить этот файл напрямую. Пропустим через новый класс ту же ошибку и ещё две:

```python
import runpy

ModelConfig = runpy.run_path("perevod/src/perevod/config.py")["ModelConfig"]
for bad in [typo_config, dict(lesson6_config, n_head=4), dict(lesson6_config, d_model=250)]:
    try:
        ModelConfig.from_dict(bad)
    except ValueError as error:
        print(error)
```

<pre class="tfs-printed" markdown="0"><code>ModelConfig: setup is {&#x27;norm&#x27;: &#x27;rms&#x27;, &#x27;ffn&#x27;: &#x27;swiglu&#x27;, &#x27;pos&#x27;: &#x27;RoPE&#x27;}, but perevod runs {&#x27;norm&#x27;: &#x27;rms&#x27;, &#x27;ffn&#x27;: &#x27;swiglu&#x27;, &#x27;pos&#x27;: &#x27;rope&#x27;} only
ModelConfig: unknown keys [&#x27;n_head&#x27;], known are [&#x27;setup&#x27;, &#x27;vocab_size&#x27;, &#x27;d_model&#x27;, &#x27;n_heads&#x27;, &#x27;d_ff&#x27;, &#x27;n_layers&#x27;, &#x27;dropout&#x27;, &#x27;pad_id&#x27;, &#x27;max_len&#x27;]
ModelConfig: 4 heads don&#x27;t split d_model=250</code></pre>

Заглавные буквы вместо строчных, пропущенная буква в имени ключа, ширина, которая не делится на число голов. Все три сообщения указывают на строку, которую надо исправить.

## 7. Весь API в две строки
{: id="7-the-public-api-two-lines-for-the-user"}

Вот всё, что должно понадобиться пользователю пакета:

```python
translator = Translator.from_pretrained()
translator("I think, therefore I am.")
```

За этими двумя строками прячутся решения, которыми мы в этом разделе и займёмся. Первое: откуда берётся модель? Пакет скачивает её из репозитория на Hub, причём просит вполне определённую **ревизию** (revision), то есть конкретный коммит этого репозитория.

Без ревизии вы получите то, что лежит в `main` сегодня. А в тот день, когда кто-нибудь загрузит туда веса получше, переводы молча изменятся у всех пользователей пакета сразу.

С ревизией новая модель дойдёт до людей только вместе с новой версией пакета, которую на этой модели проверили. Hugging Face просит для этого полный хеш коммита, все 40 знаков<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Hugging Face: model cards and their metadata, downloading at a revision.">2</a>]</sup>.

```python
%%writefile perevod/src/perevod/translator.py
import json
import warnings
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from tokenizers import Tokenizer

from . import decoding
from .config import GenerationConfig, ModelConfig
from .model import Seq2Seq

MODEL = "xmarva/perevod-en-ru"
REVISION = "4abc0d63e862ca99d2bd99cd1007e4a9fe47c358"  # tested with this commit
FILES = ["config.json", "generation_config.json", "model.safetensors", "tokenizer.json"]


class Translator:
    """Translates English into Russian with the course's Transformer.

    >>> translator = Translator.from_pretrained()
    >>> translator("I think, therefore I am.")
    """

    def __init__(self, model, tokenizer, generation):
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.generation = generation
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/src/perevod/translator.py</code></pre>

В репозитории `xmarva/perevod-en-ru` лежит модель шестого урока, упакованная на манер opus-mt: конфиг, настройки генерации, веса и токенизатор в одном месте и в одном коммите. Как он собран, покажет раздел 14.

Загрузить модель можно из репозитория или из папки на диске. Папка важнее, чем кажется: благодаря ей тесты соберут на диске игрушечную модель и загрузят её ровно тем кодом, которым пользуются люди, без всякого интернета.

```python
%%writefile -a perevod/src/perevod/translator.py

    @classmethod
    def from_pretrained(cls, model=MODEL, revision=None, device=None):
        """Load a model from a Hugging Face repository or from a local directory.

        The default model comes at the revision this version of perevod was tested with.
        """
        if model == MODEL and revision is None:
            revision = REVISION
        path = Path(model)
        if not path.is_dir():
            path = Path(snapshot_download(model, revision=revision, allow_patterns=FILES))
        config = ModelConfig.from_dict(json.loads((path / "config.json").read_text()))
        settings = json.loads((path / "generation_config.json").read_text())
        network = Seq2Seq(config)
        network.load_state_dict(load_file(path / "model.safetensors"))
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        return cls(network.to(device), tokenizer, GenerationConfig.from_dict(settings))
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/translator.py</code></pre>

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Ловушка</p>

`model.eval()` выключает дропаут. Забытый вызов — самая частая ошибка в коде, который запускает готовую модель: одно и то же предложение она начинает переводить каждый раз по-новому. В разделе 11 мы подсадим ровно этот баг и посмотрим, кто его заметит.
</div>

Теперь сам перевод. На строку метод отвечает строкой, на список списком, а об одном особом входе у него есть собственное мнение. Посмотрите, что делает с пустой строкой декодирование из ноутбуков. Сначала строка идёт одна:

```python
try:
    notebook_decoding.beam_search(notebook_model, tokenizer, [""])
except RuntimeError as error:
    print("RuntimeError:", str(error)[:90])
```

<pre class="tfs-printed" markdown="0"><code>RuntimeError: cannot reshape tensor of 0 elements into shape [1, 0, -1] because the unspecified dimensio</code></pre>

Тензор, в котором нет ни одного токена, ломает операцию смены формы где-то в глубине внимания. А теперь та же пустая строка в батче, рядом с настоящим предложением, так что длину ей придают заполнители:

```python
pair = ["", "Nobody understands me."]
print(notebook_decoding.beam_search(notebook_model, tokenizer, pair))
```

<pre class="tfs-printed" markdown="0"><code>[&#x27;Точно так вышло, что всё равно что есть.&#x27;, &#x27;Никто меня не понимает.&#x27;]</code></pre>

На этот раз ничего не падает: в ответ на просьбу перевести пустоту модель сочиняет предложение. Пустого входа она не видела ни разу, а декодер всегда пишет *хоть что-нибудь*. У тех, кто занимается машинным переводом, такое зовётся галлюцинацией.

Выходит, один и тот же вход то роняет программу, то рождает выдумку, смотря по соседям в батче. Более скверного контракта у функции, пожалуй, и быть не может. Пакет отвечает на пустой вход пустым переводом, даже не спрашивая модель, а пробелы подряд и разрывы строк, которых она тоже не видела, сжимает в один пробел:

```python
%%writefile -a perevod/src/perevod/translator.py

    def translate(self, texts, beam_size=None):
        """Translate a string or a list of strings; beam_size=1 is greedy decoding."""
        single = isinstance(texts, str)
        if single:
            texts = [texts]
        cleaned = []
        for text in texts:
            cleaned.append(self.clean(text))
        # an empty input has an empty translation: the model never sees it
        to_translate = [text for text in cleaned if text]
        done = iter(self.decode(to_translate, beam_size or self.generation.beam_size))
        translations = []
        for text in cleaned:
            translations.append(next(done) if text else "")
        return translations[0] if single else translations

    __call__ = translate

    def clean(self, text):
        text = " ".join(text.split())  # line breaks and runs of spaces become one space
        limit = self.model.config.max_len
        if len(self.tokenizer.encode(text).ids) > limit:
            warnings.warn(f"input longer than {limit} tokens is cut to fit", stacklevel=3)
        return text

    def decode(self, sentences, beam_size):
        settings = self.generation
        if beam_size == 1:
            return decoding.greedy(self.model, self.tokenizer, sentences,
                                   settings.max_tokens)
        return decoding.beam_search(self.model, self.tokenizer, sentences, beam_size,
                                    settings.alpha, settings.max_tokens)
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/translator.py</code></pre>

О слишком длинном входе пакет предупреждает, но работы не прерывает. Обрезать предложение молча было бы хуже, чем упасть: человек получил бы половину перевода и гадал, куда делась вторая.

Последний файл на Python называется `__init__.py`. Он хранит версию и заботится о том, чтобы строка `from perevod import Translator` работала, а сам по себе импорт perevod не тянул за собой PyTorch. Функция `__getattr__` на уровне модуля<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: PEP 621 (project metadata), PEP 517 (build backends), PEP 562 (module getattr).">3</a>]</sup> вызывается, только когда у модуля просят имя, которого в нём нет. Поэтому `Translator`, а с ним и PyTorch, загружается при первом обращении. Стоило ли так хитрить, покажет раздел 9.

```python
%%writefile perevod/src/perevod/__init__.py
__version__ = "0.1.0"


def __getattr__(name):
    # `import perevod` stays light, so that --help and --version answer at once;
    # PyTorch is loaded only when someone asks for the translator
    if name == "Translator":
        from .translator import Translator

        return Translator
    raise AttributeError(f"module 'perevod' has no attribute {name!r}")
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/src/perevod/__init__.py</code></pre>

## 8. Командная строка
{: id="8-a-command-line"}

Функция нужна тем, кто пишет на Python. Команда пригодится всем остальным людям, а заодно и всем остальным программам: shell-скриптам, заданиям cron, конвейерам. Наша следует самым старым обычаям терминала.

Каждый аргумент она считает отдельным предложением, а без аргументов читает строки со стандартного ввода и на каждую отвечает одной строкой перевода. Поэтому после `perevod < in.txt > out.txt` строка 17 перевода всегда соответствует строке 17 оригинала, даже если строка 17 пустая.

```python
%%writefile perevod/src/perevod/cli.py
import argparse
import sys

from . import __version__


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="perevod",
        description="Translate English into Russian, one line per argument, or, "
        "without arguments, one line per line of the standard input.",
    )
    parser.add_argument("text", nargs="*", help="sentences to translate")
    parser.add_argument("--beam-size", type=int, help="1 is greedy decoding")
    parser.add_argument("--model", help="a Hugging Face repository or a local directory")
    parser.add_argument("--revision", help="a branch, tag or commit of the repository")
    parser.add_argument("--device", help="cpu or cuda (default: cuda when there is one)")
    parser.add_argument("--version", action="version", version=f"perevod {__version__}")
    args = parser.parse_args(argv)

    texts = args.text
    if not texts:
        texts = [line.rstrip("\n") for line in sys.stdin]

    from .translator import MODEL, Translator  # PyTorch loads only when there is work to do

    translator = Translator.from_pretrained(args.model or MODEL, args.revision, args.device)
    for translation in translator.translate(texts, beam_size=args.beam_size):
        print(translation)
    return 0


if __name__ == "__main__":
    sys.exit(main())
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/src/perevod/cli.py</code></pre>

Модуль `argparse` входит в стандартную библиотеку, сам составляет справку `--help` по описаниям аргументов и сам проверяет типы. Обратите внимание, где импортируется переводчик: внутри `main`, когда аргументы уже разобраны.

Вместе с ленивым `__init__.py` это избавляет команды `perevod --help` и `perevod --version` от загрузки PyTorch. Велика ли экономия, увидим в следующем разделе.

## 9. Установка и первый перевод
{: id="9-installing-it-and-the-first-translation"}

Файлы на месте, и пакет можно установить, как любой другой. Только от редактируемой установки (editable) мы откажемся. Команда `pip install -e` кладёт вместо копии указатель на папку с исходниками, и правки действуют сразу, без переустановки. Пока вы работаете над пакетом, так и надо, и задание с тестами в CI ставит его именно этим способом.

Но при такой установке пакет и *есть* папка с исходниками, поэтому файла, который забыли положить в wheel, никто не хватится. Пропажу обнаружит лишь задание, которое ставит уже собранный wheel. А мы хотим, чтобы ноутбук работал с тем же, что получит пользователь, то есть с копией.

```python
!{sys.executable} -m pip install -q ./perevod
importlib.invalidate_caches()  # this Python started before perevod existed

import perevod
from perevod import Translator

print("perevod", perevod.__version__, "from", Path(perevod.__file__).parent)
```

<pre class="tfs-printed" markdown="0"><code>  Installing build dependencies ... done
  Getting requirements to build wheel ... done
  Preparing metadata (pyproject.toml) ... done
  Building wheel for perevod (pyproject.toml) ... done
perevod 0.1.0 from /usr/local/lib/python3.13/dist-packages/perevod</code></pre>

Судя по пути, Python нашёл пакет среди установленных (здесь эта папка называется dist-packages, а обычно site-packages), и наша рабочая папка ему не понадобилась. А вот и обещанные две строки:

```python
translator = Translator.from_pretrained(device="cpu")
translator("I think, therefore I am.")
```

<pre class="tfs-printed" markdown="0"><code>&#x27;Я думаю, поэтому я есть.&#x27;</code></pre>

Прежде чем идти дальше, проведём одну проверку, которая важнее любого будущего теста: пакет обязан переводить точно так же, как ноутбуки. Перенос кода — такая же правка, как любая другая, и если после рефакторинга ответы стали другими, это баг. Прогоним несколько предложений и прежним путём, кодом шестого урока, и через пакет:

```python
sentences = ["Do you dream in color?", "Nobody understands me.",
             "I've been learning Russian for three years.", "Where can I buy a dictionary?",
             "Tom is reading a book about the brain."]
from_notebooks = notebook_decoding.beam_search(notebook_model, tokenizer, sentences)
from_package = translator(sentences)
display(table(pd.DataFrame({"English": sentences, "perevod": from_package})))
assert from_package == from_notebooks
print("the package translates exactly like the notebook code")
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">perevod</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Do you dream in color?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты видишь сны в цвету?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Nobody understands me.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Никто меня не понимает.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I&#x27;ve been learning Russian for three years.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я уже три года учу русский язык.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Where can I buy a dictionary?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Где я могу купить словарь?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom is reading a book about the brain.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том читает книгу о мозге.</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>the package translates exactly like the notebook code</code></pre>

Теперь очередь команды. Каждая строка ниже запускает Python заново, как это делает терминал, а время взято по самому быстрому из трёх запусков:

```python
def seconds(command, repeats=3):
    fastest = None
    for _ in range(repeats):
        start = time.perf_counter()
        subprocess.run(command, capture_output=True, check=True)
        took = time.perf_counter() - start
        if fastest is None or took < fastest:
            fastest = took
    return fastest


PEREVOD = shutil.which("perevod")
LOAD = "from perevod import Translator; Translator.from_pretrained(device='cpu')"
startup = {
    "import perevod": seconds([sys.executable, "-c", "import perevod"]),
    "perevod --version": seconds([PEREVOD, "--version"]),
    "import torch": seconds([sys.executable, "-c", "import torch"]),
    "import torch, load the model": seconds([sys.executable, "-c", LOAD]),
    "perevod 'Nobody understands me.'": seconds([PEREVOD, "Nobody understands me."]),
}
for command, took in startup.items():
    print(f"{took:.2f} s  {command}")
```

<pre class="tfs-printed" markdown="0"><code>0.09 s  import perevod
0.09 s  perevod --version
2.24 s  import torch
2.97 s  import torch, load the model
3.01 s  perevod &#x27;Nobody understands me.&#x27;</code></pre>

```python
fig, ax = plt.subplots(figsize=(8, 3))
bars = ax.barh(list(startup), list(startup.values()), color=[
    COLORS["data"], COLORS["data"], COLORS["muted"], COLORS["muted"], COLORS["enc"]])
ax.bar_label(bars, fmt="{:.2f} s", padding=4, fontsize=9, color=COLORS["muted"])
ax.invert_yaxis()
ax.set_xlabel("seconds, fastest of three runs")
ax.set_title("Where a command spends its time")
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/07/ru/output-01.png" alt="Почти всё время команда ждёт, пока загрузятся PyTorch и модель. Команды import perevod и perevod --version укладываются в 0,09 с, один импорт PyTorch занимает 2,24 с, вместе с загрузкой модели выходит 2,97 с, а перевод предложения целиком 3,01 с" loading="lazy">

<p class="takeaway" markdown="1">Дороже всего обходится сам импорт PyTorch: 2,24 с из тех 3,01 с, за которые переводится одно предложение.</p>

Командам `perevod --version` и `perevod --help` он не нужен, и отвечают они почти за то же время, какое требуется самому Python, чтобы запуститься. Перевод платит сначала за PyTorch, потом за загрузку модели. Во что обходится собственно работа над предложением, видно по разнице между двумя нижними полосами, и разницу эту ещё надо разглядеть.

Первые два взноса каждый новый процесс платит заново. Это и есть довод в пользу сервера, который мы построим на следующем уроке: он загрузит модель один раз и больше её не отпустит.

Команда за работой, на файле с пустой строкой посередине:

```python
write("sentences.txt", """
Memory is the diary we all carry about with us.

Mary has two brothers and a sister.
""")
!perevod < sentences.txt > translations.txt
!paste -d '|' sentences.txt translations.txt
```

<pre class="tfs-printed" markdown="0"><code>Memory is the diary we all carry about with us.|Матери — это дневник, который мы все берём с собой.
|
Mary has two brothers and a sister.|У Мэри два брата и сестра.
</code></pre>

Вошли три строки, вышли три, и пустая осталась пустой.

## 10. Тесты четырёх видов
{: id="10-tests"}

Каждый урок курса проверяет себя с помощью `assert`: своё внимание сличает с вниманием PyTorch, декодирование батчами с переводом по одному предложению. Но срабатывают эти проверки, только когда кто-нибудь выполняет ноутбук. Тест — такая же проверка, записанная в отдельный файл. При каждом изменении её запускает программа, которая поднимает шум, если что-то не сошлось.

Когда проверяют модель, труднее всего решить, что именно утверждать. «Перевод хороший» тестом не станет. Проверить можно кое-что поскромнее, и таких проверок четыре вида:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/07/ru/test-kinds-light.png" width="760" alt="Четыре вида тестов для пакета с моделью. Тесты конфига и обвязки обходятся без настоящей модели и выполняются за миллисекунды. Тестам инвариантов хватает крошечной случайной модели. Эталонные тесты прогоняют опубликованную модель на дюжине предложений и ловят любую перемену в ответе. Порог качества оценивает модель на тестовых данных и ловит ту, что стала хуже в среднем" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/07/ru/test-kinds-dark.png" width="760" alt="Четыре вида тестов для пакета с моделью. Тесты конфига и обвязки обходятся без настоящей модели и выполняются за миллисекунды. Тестам инвариантов хватает крошечной случайной модели. Эталонные тесты прогоняют опубликованную модель на дюжине предложений и ловят любую перемену в ответе. Порог качества оценивает модель на тестовых данных и ловит ту, что стала хуже в среднем" loading="lazy">

Двум первым видам настоящая модель не нужна, и в этом их сила: они выполняются за миллисекунды, без интернета, при каждом пуше.

Второй вид держится на одной хитрости: модель для него берут крошечную и случайную. Двадцать слов, шестнадцать чисел в векторе, веса из генератора с закреплённым зерном. Переводит она ахинею, и пусть, ведь эти тесты проверяют то, что обязано выполняться при *любых* весах.

Правил у pytest немного. Он собирает все файлы с именами вида `test_*.py`, запускает в них каждую функцию, чьё имя начинается с `test_`, и сообщает о провале, если `assert` оказался ложным или наружу вырвалось исключение.

Всё, что тесту понадобится, он перечисляет в своих аргументах. По каждому имени pytest находит **фикстуру** (fixture), функцию с пометкой `@pytest.fixture`. Ищет он её в файле самого теста и в `conftest.py`, а найдя, вызывает и передаёт результат тесту.

С пометкой `scope="session"` фикстура создаётся один раз на весь запуск, без неё создавалась бы заново для каждого теста. А `tmp_path_factory` входит в число собственных фикстур pytest и раздаёт временные папки. Вот крошечная модель в виде фикстуры:

```python
%%writefile perevod/tests/conftest.py
import json

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

from perevod import Translator
from perevod.config import GenerationConfig, ModelConfig
from perevod.model import Seq2Seq

# a model small enough to build in a millisecond: twenty words, random weights. It
# translates nonsense, which is fine: these tests check what must hold for any weights
SPECIAL = ["<pad>", "<unk>", "<bos>", "<eos>"]
WORDS = SPECIAL + ["i", "think", "therefore", "am", ".", ",", "tom", "reads", "a", "book",
                   "?", "я", "думаю", "том", "читает", "книгу"]
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/tests/conftest.py</code></pre>

```python
%%writefile -a perevod/tests/conftest.py


def tiny_tokenizer():
    vocab = {}
    for token_id, word in enumerate(WORDS):
        vocab[word] = token_id
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.add_special_tokens(SPECIAL)  # so that decoding leaves them out
    tokenizer.normalizer = normalizers.Lowercase()
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return tokenizer
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/tests/conftest.py</code></pre>

```python
%%writefile -a perevod/tests/conftest.py


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-model")
    tiny_tokenizer().save(str(path / "tokenizer.json"))
    config = ModelConfig(setup={"norm": "rms", "ffn": "swiglu", "pos": "rope"},
                         vocab_size=len(WORDS), d_model=16, n_heads=2, d_ff=32, n_layers=2,
                         dropout=0.1, max_len=32)
    torch.manual_seed(0)
    save_file(Seq2Seq(config).state_dict(), path / "model.safetensors")
    (path / "config.json").write_text(json.dumps(config.to_dict()))
    generation = GenerationConfig(beam_size=3, max_tokens=10)
    (path / "generation_config.json").write_text(json.dumps(generation.to_dict()))
    return path


@pytest.fixture
def translator(tiny_dir):
    return Translator.from_pretrained(str(tiny_dir), device="cpu")
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/tests/conftest.py</code></pre>

Тесты конфига самые простые: каждый проверяет, что негодное значение определённого рода не пройдёт, и сообщает об этом своим именем. Хорошее имя теста читается как предложение о коде. Когда тест упадёт, человек увидит прежде всего одно это имя, набранное красным.

```python
%%writefile perevod/tests/test_config.py
import pytest

from perevod.config import GenerationConfig, ModelConfig

LLAMA_STYLE = {"norm": "rms", "ffn": "swiglu", "pos": "rope"}


def test_a_typo_in_a_key_is_an_error():
    with pytest.raises(ValueError, match="n_head"):
        ModelConfig.from_dict({"setup": LLAMA_STYLE, "vocab_size": 100, "n_head": 4})


def test_another_design_is_an_error():
    with pytest.raises(ValueError, match="setup"):
        ModelConfig(setup={**LLAMA_STYLE, "norm": "layer"}, vocab_size=100)


def test_the_heads_must_split_the_width():
    with pytest.raises(ValueError, match="heads"):
        ModelConfig(setup=LLAMA_STYLE, vocab_size=100, d_model=250, n_heads=4)


def test_a_beam_needs_at_least_one_hypothesis():
    with pytest.raises(ValueError, match="beam_size"):
        GenerationConfig(beam_size=0)


def test_a_config_survives_a_round_trip():
    config = ModelConfig(setup=LLAMA_STYLE, vocab_size=100)
    assert ModelConfig.from_dict(config.to_dict()) == config
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/tests/test_config.py</code></pre>

Инварианты, то есть свойства, которые верны при любых весах, мы вложили в модель ещё на втором уроке. Позиция не должна видеть токенов, идущих после неё: поменяйте два последних токена перевода, и оценки на первых трёх позициях не должны шелохнуться. А заполнитель вообще ничего не должен менять, и то же предложение с двумя добавленными `<pad>` обязано получить те же оценки.

```python
%%writefile perevod/tests/test_model.py
import torch

from perevod.config import ModelConfig
from perevod.model import Seq2Seq


def tiny_model():
    torch.manual_seed(0)
    config = ModelConfig(setup={"norm": "rms", "ffn": "swiglu", "pos": "rope"},
                         vocab_size=20, d_model=16, n_heads=2, d_ff=32, n_layers=2,
                         max_len=32)
    return Seq2Seq(config).eval()


def test_a_position_does_not_see_the_tokens_after_it():
    model = tiny_model()
    src = torch.tensor([[5, 6, 7, 8]])
    tgt = torch.tensor([[2, 9, 10, 11, 12]])
    changed = tgt.clone()
    changed[0, 3:] = torch.tensor([13, 14])
    before, after = model(src, tgt), model(src, changed)
    assert torch.allclose(before[0, :3], after[0, :3], atol=1e-6)
    assert not torch.allclose(before[0, 3:], after[0, 3:])


def test_padding_the_source_changes_nothing():
    model = tiny_model()
    src = torch.tensor([[5, 6, 7]])
    padded = torch.tensor([[5, 6, 7, 0, 0]])
    tgt = torch.tensor([[2, 9, 10]])
    assert torch.allclose(model(src, tgt), model(padded, tgt), atol=1e-5)
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/tests/test_model.py</code></pre>

У декодирования инварианты свои. Лучевой поиск с одним-единственным лучом по определению совпадает с жадным декодированием.

Батч обязан переводить каждое предложение точно так же, как если бы оно пришло в одиночку. На четвёртом уроке мы убедились в этом однажды, теперь будем убеждаться всегда. И наконец, на одинаковый вход полагается одинаковый ответ: этот тест заметит модель, которую забыли в режиме обучения.

```python
%%writefile perevod/tests/test_decoding.py
from perevod import decoding

SENTENCES = ["i think therefore i am .", "tom reads a book", "i am ?", "tom"]


def test_a_beam_of_one_is_greedy_decoding(translator):
    model, tokenizer = translator.model, translator.tokenizer
    greedy = decoding.greedy(model, tokenizer, SENTENCES, max_tokens=10)
    beam = decoding.beam_search(model, tokenizer, SENTENCES, beam_size=1, max_tokens=10)
    assert beam == greedy


def test_a_batch_translates_like_one_sentence_at_a_time(translator):
    alone = []
    for sentence in SENTENCES:
        alone.append(translator.translate(sentence))
    assert translator.translate(SENTENCES) == alone


def test_the_same_input_gives_the_same_translation(translator):
    assert translator.translate(SENTENCES) == translator.translate(SENTENCES)
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/tests/test_decoding.py</code></pre>

Тесты переводчика повторяют обещания раздела 7, по тесту на каждое:

```python
%%writefile perevod/tests/test_translator.py
import pytest


def test_an_empty_input_has_an_empty_translation(translator):
    assert translator.translate(["", "   ", "tom reads"])[:2] == ["", ""]


def test_a_string_gives_a_string_and_a_list_gives_a_list(translator):
    assert isinstance(translator.translate("tom reads"), str)
    assert isinstance(translator.translate(["tom reads"]), list)


def test_spaces_and_line_breaks_change_nothing(translator):
    expected = translator.translate("tom reads a book")
    assert translator.translate("tom  reads\na book") == expected


def test_a_long_input_is_cut_with_a_warning(translator):
    long_text = " ".join(["tom reads a book ."] * 10)  # 50 tokens, the model has 32 places
    with pytest.warns(UserWarning, match="cut"):
        translation = translator.translate(long_text)
    assert isinstance(translation, str)
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/tests/test_translator.py</code></pre>

Командную строку мы проверяем двумя способами: в отдельном процессе, как её запускает пользователь, и прямым вызовом `main`. Во втором случае помогают две фикстуры pytest: `capsys` перехватывает напечатанное, а `monkeypatch` на время одного теста подменяет стандартный ввод. Второй по счёту тест следит за обещанием из раздела 7, что импорт perevod не потянет за собой PyTorch.

```python
%%writefile perevod/tests/test_cli.py
import io
import subprocess
import sys

from perevod import __version__
from perevod.cli import main


def run_python(*args):
    command = [sys.executable, *args]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def test_the_version():
    assert run_python("-m", "perevod.cli", "--version") == f"perevod {__version__}"


def test_importing_the_package_does_not_load_pytorch():
    assert run_python("-c", "import sys, perevod; print('torch' in sys.modules)") == "False"


def test_each_argument_gives_one_line(tiny_dir, capsys):
    main(["--model", str(tiny_dir), "--device", "cpu", "tom reads", "i think"])
    assert len(capsys.readouterr().out.splitlines()) == 2


def test_one_line_in_one_line_out(tiny_dir, capsys, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO("tom reads\n\ni think\n"))
    main(["--model", str(tiny_dir), "--device", "cpu"])
    lines = capsys.readouterr().out.splitlines()
    # an empty line stays empty: line n of the output is the translation of line n
    assert len(lines) == 3
    assert lines[1] == ""
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/tests/test_cli.py</code></pre>

Все быстрые тесты разом:

```python
!cd perevod && {sys.executable} -m pytest -q -m "not slow" -p no:cacheprovider --color=no
```

<pre class="tfs-printed" markdown="0"><code>..................                                                       [100%]
18 passed in 0.80s
</code></pre>

Меньше секунды, и настоящая модель не понадобилась ни одному. Она нужна двум последним видам.

**Эталонный тест** (golden test) записывает, как опубликованная модель переводит сегодня, и падает, когда это меняется. Верны ли переводы, ему всё равно. Некоторые из наших неверны, и эталонный файл бережно хранит ошибки наравне со всем прочим.

Ловит он *перемены*: обновление библиотеки, рефакторинг, новую версию токенизатора. Если перемена задумана, файл обновляют в том же коммите, и в диффе виден каждый перевод, который стал другим. Запишем эталон:

```python
GOLDEN = ["I think, therefore I am.", "Do you dream in color?",
          "Tom is reading a book about the brain.", "My doctor said she was tired.",
          "The researcher said she was exhausted.",
          "Language is a dialect with an army and navy.",
          "I've been learning Russian for three years.",
          "We don't remember days, we remember moments.",
          "Mary has two brothers and a sister.", "Where can I buy a dictionary?",
          "Memory is the diary we all carry about with us.", "Nobody understands me."]
golden = {}
for english, russian in zip(GOLDEN, translator(GOLDEN), strict=True):
    golden[english] = russian
Path("perevod/tests/golden.json").write_text(
    json.dumps(golden, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
display(table(pd.DataFrame({"English": list(golden), "perevod": list(golden.values())})))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">perevod</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I think, therefore I am.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я думаю, поэтому я есть.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Do you dream in color?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты видишь сны в цвету?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom is reading a book about the brain.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том читает книгу о мозге.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">My doctor said she was tired.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой врач сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The researcher said she was exhausted.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследование сказала, что она изнурена.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Language is a dialect with an army and navy.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Язык — это диалект с армией и флотом.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I&#x27;ve been learning Russian for three years.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я уже три года учу русский язык.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">We don&#x27;t remember days, we remember moments.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы не помним несколько дней, а помним мы помним.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Mary has two brothers and a sister.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У Мэри два брата и сестра.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Where can I buy a dictionary?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Где я могу купить словарь?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Memory is the diary we all carry about with us.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Матери — это дневник, который мы все берём с собой.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Nobody understands me.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Никто меня не понимает.</td></tr></tbody></table></div>

Прочтите правый столбец без снисхождения. Память (memory) превратилась в «Матери», а врач, о котором по-английски сказано *she*, в русском переводе оказался мужчиной. Ошибки обоих сортов измерит раздел 13.

За пределами ноутбука ячейка, которая записывает этот файл, становится маленьким скриптом рядом с тестами, и запускают его вручную, когда перемена задумана. Записывайте эталон на такой же машине, на каких работает CI. Вычисления с плавающей запятой чуть-чуть расходятся на разных процессорах и видеокартах и с разными математическими библиотеками, и там, где два варианта почти равны, лучевой поиск может выбрать другое слово.

Тест на **порог качества** переводит 500 предложений из тестовых данных и падает, если chrF опустилась ниже черты, проведённой на несколько пунктов под сегодняшней оценкой. Отдельные предложения его не волнуют, он следит за средним. Оба теста помечены словом `slow`: им надо скачать модель, поэтому быстрый прогон их пропускает, а CI запускает по особому расписанию.

Переменная `pytestmark` ставит метку сразу всем тестам файла, ключ `-m "not slow"` их исключает, а сама метка записана в `pyproject.toml`, чтобы pytest её знал и предупредил, если в ней опечатаются.

```python
%%writefile perevod/tests/test_quality.py
import json
from pathlib import Path

import pandas as pd
import pytest
import sacrebleu
from huggingface_hub import hf_hub_download

from perevod import Translator

# these tests download the published model: `pytest -m "not slow"` skips them
pytestmark = pytest.mark.slow

GOLDEN = Path(__file__).parent / "golden.json"
DATA = "xmarva/tfs-tatoeba-en-ru"
DATA_REVISION = "540be5b93bf77cd0846b02d55f2558a5596887a9"
CHRF_FLOOR = 57.0  # three points under what the published model scores on this sample


@pytest.fixture(scope="module")
def published():
    return Translator.from_pretrained(device="cpu")


def test_the_published_model_translates_as_it_did(published):
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert published.translate(list(golden)) == list(golden.values())


def test_chrf_on_a_sample_of_the_test_set(published):
    path = hf_hub_download(DATA, "data/test.parquet", repo_type="dataset",
                           revision=DATA_REVISION)
    test = pd.read_parquet(path).sample(500, random_state=0)
    chrf = sacrebleu.corpus_chrf(published.translate(list(test.en)), [list(test.ru)]).score
    assert chrf >= CHRF_FLOOR
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/tests/test_quality.py</code></pre>

```python
!cd perevod && {sys.executable} -m pytest -q -p no:cacheprovider --color=no
```

<pre class="tfs-printed" markdown="0"><code>....................                                                     [100%]
20 passed in 47.99s
</code></pre>

## 11. Ловят ли тесты баги?
{: id="11-do-the-tests-catch-bugs"}

Двадцать пройденных тестов доказывают, что код делает то, что они проверяют, а об остальном молчат. Чтобы измерить сам набор тестов, сломайте код нарочно и посчитайте, как часто тесты это заметят.

Называется это **мутационным тестированием**, а придумали его [Демилло, Липтон и Сэйуорд (1978)](https://doi.org/10.1109/C-M.1978.218136). Каждый нарочно внесённый баг зовётся мутантом, и тест, который из-за него упал, мутанта *убивает*. Инструменты вроде mutmut плодят мутантов тысячами, подменяя операторы и константы.

Наших мы вывели вручную. Подменой оператора не получить тех багов, которые в коде моделей по-настоящему важны, вроде забытого `model.eval()`, да и каждый прогон нашего набора длится больше минуты.

Вот десять мутантов, и каждый повторяет ошибку, какая случается в настоящем коде. Маска сдвинута на одну позицию, забыт `model.eval()`, пропал множитель, на штраф за длину умножают, хотя надо делить, переводы возвращаются в порядке отсортированного батча, а об исходном никто не вспомнил. Любой баг сводится к замене в одном-двух файлах:

```python
ENCODER_MASK = "        mask = (src != self.config.pad_id)[:, None, None, :]"
MUTANTS = {
    "the decoder sees the next token": [("model.py", ".tril()", ".tril(1)")],
    "the encoder ignores padding": [
        ("model.py", ENCODER_MASK, "        mask = None")],
    "embeddings are not scaled": [("model.py", " * math.sqrt(self.config.d_model)", "")],
    "positions are forgotten": [("model.py", "if angles is not None:", "if False:")],
    "length penalty inverted": [
        ("decoding.py", "total / length_penalty", "total * length_penalty")],
    "dropout left on": [
        ("translator.py", "self.model = model.eval()", "self.model = model"),
        ("decoding.py", "    model.eval()\n", "")],
    "empty input reaches the model": [
        ("translator.py", "[text for text in cleaned if text]", "cleaned"),
        ("translator.py", 'next(done) if text else ""', "next(done)")],
    "no warning for a long input": [("translator.py", "> limit:", "> 10 * limit:")],
    "translations come back in the wrong order": [
        ("decoding.py", "translations[i] = tokenizer.decode(best",
         "translations[k] = tokenizer.decode(best")],
    "input lines keep their newline": [("cli.py", 'line.rstrip("\\n")', "line")],
}
```

Для каждого мутанта берём свежую копию пакета, вносим замены и прогоняем на этой копии весь набор тестов. Подключается она через `PYTHONPATH`, который ставит её папку `src/` в начало пути поиска. Это ровно тот обходной путь, от которого структура с папкой src уберегает неосторожных, и здесь мы сворачиваем на него намеренно.

```python
def run_tests(project):
    environment = dict(os.environ, PYTHONPATH=str(project / "src"))
    command = [sys.executable, "-m", "pytest", "-q", "-rf", "--tb=no", "--color=no",
               "-p", "no:cacheprovider"]
    result = subprocess.run(command, cwd=project, env=environment, capture_output=True,
                            text=True)
    failed = []
    for line in result.stdout.splitlines():
        if line.startswith("FAILED"):
            failed.append(line.split()[1].split("::")[1])
    return failed


def mutate(name, edits):
    project = WORK_DIR / "mutants" / name.replace(" ", "-")
    shutil.rmtree(project, ignore_errors=True)
    shutil.copytree("perevod", project)
    for module, old, new in edits:
        path = project / "src" / "perevod" / module
        source = path.read_text(encoding="utf-8")
        assert old in source, (name, old)  # the bug must really be planted
        path.write_text(source.replace(old, new), encoding="utf-8")
    return project
```

```python
def run_mutants():
    killed_by = {}
    start = time.perf_counter()
    for name, edits in MUTANTS.items():
        killed_by[name] = run_tests(mutate(name, edits))
        print(f"{name}: {len(killed_by[name])} failing tests")
    print(f"{time.perf_counter() - start:.0f} s for {len(MUTANTS)} mutants")
    return killed_by


first_run = run_mutants()
```

<pre class="tfs-printed" markdown="0"><code>the decoder sees the next token: 2 failing tests
the encoder ignores padding: 2 failing tests
embeddings are not scaled: 2 failing tests
positions are forgotten: 2 failing tests
length penalty inverted: 1 failing tests
dropout left on: 4 failing tests
empty input reaches the model: 0 failing tests
no warning for a long input: 1 failing tests
translations come back in the wrong order: 2 failing tests
input lines keep their newline: 0 failing tests
668 s for 10 mutants</code></pre>

Какой тест убил какого мутанта, видно на решётке:

```python
def show_grid(killed_by, title):
    test_names = []
    for path in sorted(Path("perevod/tests").glob("test_*.py")):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                test_names.append(node.name)
    catching = []
    for test in test_names:
        for failed in killed_by.values():
            if test in failed and test not in catching:
                catching.append(test)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for row, mutant in enumerate(MUTANTS):
        for col, test in enumerate(catching):
            colour = COLORS["dec"] if test in killed_by[mutant] else COLORS["grid"]
            ax.add_patch(plt.Rectangle((col, row), 0.92, 0.88, color=colour))
    ax.set_xlim(0, len(catching))
    ax.set_ylim(len(MUTANTS), 0)
    labels = [test.removeprefix("test_").replace("_", " ") for test in catching]
    ax.set_xticks([k + 0.46 for k in range(len(catching))], labels, rotation=60,
                  ha="right", fontsize=8)
    ax.set_yticks([k + 0.44 for k in range(len(MUTANTS))], list(MUTANTS), fontsize=9)
    ax.tick_params(length=0)
    ax.grid(False)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_title(title)
    plt.show()


show_grid(first_run, "Ten planted bugs and the tests that failed because of them")
```

<img class="tfs-output" src="/assets/posts/tfs/07/ru/output-02.png" alt="Десять подсаженных багов и тесты, которые из-за них упали. По строкам баги, по столбцам тесты, красная клетка означает, что тест упал. Чаще всего падает тест «опубликованная модель переводит как прежде», а в строках «пустой вход доходит до модели» и «символ конца строки не убран» красных клеток нет" loading="lazy">

Читайте решётку по столбцам. Тесты инвариантов со своей случайной моделью на двадцать слов ловят поломки в самом устройстве: маску, из-за которой декодер подглядывает, энкодер, который смотрит на заполнитель, невыключенный дропаут. Остального им не видно.

Пропавший $$\sqrt{d_{\text{model}}}$$ или забытые позиции не нарушают ни одного свойства, верного для случайных весов. Они портят только модель, которая с ними *училась*, и замечают это лишь два теста, где работает настоящая модель.

С перевёрнутым штрафом за длину лучевой поиск выбирает другие варианты перевода, и эталонный тест падает. А среднее по 500 предложениям сдвигается слишком мало, чтобы пересечь порог chrF. Порог, поставленный на несколько пунктов ниже сегодняшней оценки, ловит большие провалы и пропускает малые. Эталонный тест ловит любую перемену, в том числе такую мелкую, какой по оценке никто бы не увидел.

Последний мутант пережил всё, и упрекнуть тесты не в чем. Переводчик сжимает пробелы, поэтому строка, за которой остался символ конца строки, переводится точно так же, как строка без него. Выживший мутант ещё не доказывает, что не хватает теста: порой он вносит изменение, которое ничего не меняет. Специалисты называют такого мутанта **эквивалентным**.

Две другие строки должны насторожить. Пустой вход, дошедший до модели, тоже пережил все тесты, хотя один из них, `test_an_empty_input_has_an_empty_translation`, написан ровно против этого бага.

И переводы, вернувшиеся не в том порядке, прошли тест на батч, `test_a_batch_translates_like_one_sentence_at_a_time`, хотя ловить их и есть его работа. Заметили неладное только медленные тесты. Построим крошечную модель, на которой работают быстрые, точно так же, как её строит `conftest.py`, и дадим ей четыре предложения из теста на батч:

```python
import torch
from perevod.config import GenerationConfig, ModelConfig
from perevod.model import Seq2Seq

conftest = runpy.run_path("perevod/tests/conftest.py")
tiny_config = ModelConfig(setup={"norm": "rms", "ffn": "swiglu", "pos": "rope"},
                          vocab_size=len(conftest["WORDS"]), d_model=16, n_heads=2, d_ff=32,
                          n_layers=2, dropout=0.1, max_len=32)
torch.manual_seed(0)
tiny = Translator(Seq2Seq(tiny_config), conftest["tiny_tokenizer"](),
                  GenerationConfig(beam_size=3, max_tokens=10))
print(tiny(["i think therefore i am .", "tom reads a book", "i am ?", "tom"]))
```

<pre class="tfs-printed" markdown="0"><code>[&#x27;&#x27;, &#x27;&#x27;, &#x27;&#x27;, &#x27;&#x27;]</code></pre>

Каждое предложение превратилось в пустую строку. Случайный декодер пишет одни служебные токены, а при превращении в текст их выбрасывают. Этим и объясняются обе загадки.

У пустого входа перевод пустой, дошёл он до модели или нет, а четыре одинаковых ответа могут вернуться в каком угодно порядке. Когда все ответы одинаковы, верный от неверного этим двум тестам не отличить.

Починка стоит секунд десять на прогон: пусть крошечная модель чему-нибудь научится. Составим из её двадцати слов четыре пары предложений, и она вызубрит их за двести шагов Adam, в цикле обучения из третьего урока, только без расписания скорости обучения. Вот вторая редакция `conftest.py`:

```python
%%writefile perevod/tests/conftest.py
import json

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers

from perevod import Translator
from perevod.config import GenerationConfig, ModelConfig
from perevod.decoding import pad
from perevod.model import Seq2Seq

# a model small enough to train in a second: twenty words, four sentence pairs learned by
# heart, so that different sentences get different translations
SPECIAL = ["<pad>", "<unk>", "<bos>", "<eos>"]
WORDS = SPECIAL + ["i", "think", "therefore", "am", ".", ",", "tom", "reads", "a", "book",
                   "?", "я", "думаю", "том", "читает", "книгу"]
PAIRS = {"i think therefore i am .": "я думаю .", "tom reads a book": "том читает книгу",
         "i am ?": "я ?", "tom": "том"}
```

<pre class="tfs-printed" markdown="0"><code>Overwriting perevod/tests/conftest.py</code></pre>

```python
%%writefile -a perevod/tests/conftest.py


def tiny_tokenizer():
    vocab = {}
    for token_id, word in enumerate(WORDS):
        vocab[word] = token_id
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.add_special_tokens(SPECIAL)  # so that decoding leaves them out
    tokenizer.normalizer = normalizers.Lowercase()
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return tokenizer


def learn_pairs(model, tokenizer, steps=200):
    bos, eos = tokenizer.token_to_id("<bos>"), tokenizer.token_to_id("<eos>")
    sources, targets = [], []
    for english, russian in PAIRS.items():
        sources.append(tokenizer.encode(english).ids)
        targets.append([bos] + tokenizer.encode(russian).ids + [eos])
    src, tgt = pad(sources, 0, "cpu"), pad(targets, 0, "cpu")
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(steps):
        logits = model(src, tgt[:, :-1])
        loss = F.cross_entropy(logits.transpose(1, 2), tgt[:, 1:], ignore_index=0)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/tests/conftest.py</code></pre>

```python
%%writefile -a perevod/tests/conftest.py


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("tiny-model")
    tokenizer = tiny_tokenizer()
    tokenizer.save(str(path / "tokenizer.json"))
    config = ModelConfig(setup={"norm": "rms", "ffn": "swiglu", "pos": "rope"},
                         vocab_size=len(WORDS), d_model=16, n_heads=2, d_ff=32, n_layers=2,
                         dropout=0.1, max_len=32)
    torch.manual_seed(0)
    model = Seq2Seq(config)
    learn_pairs(model, tokenizer)
    save_file(model.state_dict(), path / "model.safetensors")
    (path / "config.json").write_text(json.dumps(config.to_dict()))
    generation = GenerationConfig(beam_size=3, max_tokens=10)
    (path / "generation_config.json").write_text(json.dumps(generation.to_dict()))
    return path


@pytest.fixture
def pairs():
    return PAIRS


@pytest.fixture
def translator(tiny_dir):
    return Translator.from_pretrained(str(tiny_dir), device="cpu")
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/tests/conftest.py</code></pre>

В тестах декодирования меняются две вещи. Во-первых, работают они теперь на четырёх выученных предложениях, причём тест на батч сперва убеждается, что переводы у них разные, чтобы больше не проходить вхолостую. Во-вторых, появился новый тест: крошечная модель обязана перевести то, что выучила. Это эталонный тест в миниатюре, и скачивать для него ничего не надо.

```python
%%writefile perevod/tests/test_decoding.py
from perevod import decoding


def test_a_beam_of_one_is_greedy_decoding(translator, pairs):
    model, tokenizer = translator.model, translator.tokenizer
    greedy = decoding.greedy(model, tokenizer, list(pairs), max_tokens=10)
    beam = decoding.beam_search(model, tokenizer, list(pairs), beam_size=1, max_tokens=10)
    assert beam == greedy


def test_a_batch_translates_like_one_sentence_at_a_time(translator, pairs):
    alone = []
    for sentence in pairs:
        alone.append(translator.translate(sentence))
    assert len(set(alone)) == len(alone)  # otherwise the order of the results can't be seen
    assert translator.translate(list(pairs)) == alone


def test_the_same_input_gives_the_same_translation(translator, pairs):
    assert translator.translate(list(pairs)) == translator.translate(list(pairs))


def test_the_tiny_model_translates_what_it_learned(translator, pairs):
    assert translator.translate(list(pairs)) == list(pairs.values())
```

<pre class="tfs-printed" markdown="0"><code>Overwriting perevod/tests/test_decoding.py</code></pre>

```python
!cd perevod && {sys.executable} -m pytest -q -m "not slow" -p no:cacheprovider --color=no
```

<pre class="tfs-printed" markdown="0"><code>...................                                                      [100%]
19 passed, 2 deselected in 12.99s
</code></pre>

Счёт по-прежнему идёт на секунды, даже вместе с обучением. Выпустим тех же десять мутантов против улучшенных тестов:

```python
second_run = run_mutants()
show_grid(second_run, "The same bugs against the improved tests")
```

<pre class="tfs-printed" markdown="0"><code>the decoder sees the next token: 4 failing tests
the encoder ignores padding: 2 failing tests
embeddings are not scaled: 2 failing tests
positions are forgotten: 3 failing tests
length penalty inverted: 1 failing tests
dropout left on: 3 failing tests
empty input reaches the model: 2 failing tests
no warning for a long input: 1 failing tests
translations come back in the wrong order: 5 failing tests
input lines keep their newline: 0 failing tests
744 s for 10 mutants</code></pre>

<img class="tfs-output" src="/assets/posts/tfs/07/ru/output-03.png" alt="Те же баги против улучшенных тестов. Баги «пустой вход доходит до модели» и «переводы возвращаются не в том порядке» теперь ловят и быстрые тесты. Без красных клеток осталась одна строка, «символ конца строки не убран»" loading="lazy">

Обе тревожные строки покраснели, как им и положено. На пустом входе падает теперь и его собственный тест, и тест командной строки, потому что модель, которая чему-то научилась, пишет предложение там, где его быть не должно. На переводах в неверном порядке падают три быстрых теста, а раньше не падал ни один.

Забытые позиции, для которых раньше требовалась настоящая модель, ловятся теперь без интернета: свои предложения крошечная модель учила с RoPE и без него повторить не может. А на декодере, который подглядывает следующий токен, падают три быстрых теста вместо одного. Прежде без интернета его ловил только тест на каузальность.

Два слабых места остались как были, и это тоже полезно знать. Пропавший $$\sqrt{d_{\text{model}}}$$ по-прежнему замечает только настоящая модель: крошечная вызубрила свои четыре предложения так крепко, что другой масштаб эмбеддингов ей нипочём. И штраф за длину всё так же держится на одном эталонном тесте, ведь на четырёх коротких предложениях лучевому поиску не из чего выбирать.

Зато одна строка стала хуже. Невыключенный дропаут раньше ловили четыре теста, теперь три. Столбец «одинаковый вход даёт одинаковый перевод» пропал с решётки: тест `test_the_same_input_gives_the_same_translation` на этот раз никого не убил.

Модель, которая знает четыре предложения назубок, так уверена в себе, что дропаут сбивает её лишь иногда. В этом прогоне оба перевода совпали, и тест прошёл, хотя дропаут никто не выключил.

Вот так тест, который сравнивает ответы, может растерять всю свою силу, когда под ним меняется модель, и никто об этом не объявит. На восьмом уроке мы добавим прямую проверку, что модель переводчика не осталась в режиме обучения.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Две решётки показывают то самое разделение труда, которое обещали четыре вида тестов: быстрые ловят то, что ломает устройство, медленные — то, что портит качество. А мутационное тестирование помогает узнать, кто из них чем занят и какой тест только делал вид, что работает.
</div>

## 12. Пусть тесты запускает GitHub
{: id="12-continuous-integration"}

Тесты, о которых кто-то должен помнить, рано или поздно перестают запускать. **Непрерывная интеграция** (continuous integration, CI) запускает их сама, на чистой машине, при каждом изменении. Для публичных репозиториев GitHub Actions бесплатен<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: GitHub: Actions billing for public repositories, matrix jobs.">4</a>]</sup>, а рабочий процесс (workflow) описывают в файле YAML и кладут в папку `.github/workflows/`:

```python
write(".github/workflows/perevod.yml", """
name: perevod

on:
  push:
    branches: [main]
    paths: ["perevod/**", ".github/workflows/perevod.yml"]
  pull_request:
    paths: ["perevod/**", ".github/workflows/perevod.yml"]
  schedule:
    - cron: "0 6 * * 1"  # Mondays: the published model against the golden file

defaults:
  run:
    working-directory: perevod  # the package lives in a folder of the course repository

env:
  # PyTorch's CPU build, without gigabytes of CUDA libraries
  PIP_EXTRA_INDEX_URL: https://download.pytorch.org/whl/cpu

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python: ["3.10", "3.13"]  # the oldest Python the package promises, and the newest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: ${{ matrix.python }}
      - run: pip install -e ".[test]"
      - run: ruff check .
      - run: pytest -q -m "not slow"

  wheel:
    # tests import the package from its folder; this job checks what users install
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: "3.12"
      - run: pip wheel --no-deps --wheel-dir dist .
      - run: pip install dist/*.whl
      - name: The installed command works outside the source tree
        working-directory: /tmp
        run: perevod --version

  quality:
    # slow, downloads the model: on main, on Mondays, on pull requests labelled "model"
    if: >-
      github.event_name != 'pull_request' ||
      contains(github.event.pull_request.labels.*.name, 'model')
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: "3.12"
      - uses: actions/cache@v6
        with:
          path: ~/.cache/huggingface
          key: huggingface-${{ hashFiles('perevod/src/perevod/translator.py') }}
      - run: pip install -e ".[test]"
      - run: pytest -q -m slow
""")
```

В нём три задания, и каждое отвечает на свой вопрос.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/07/ru/ci-light.png" width="760" alt="Рабочий процесс CI у пакета perevod. Его запускает пуш в main, пулл-реквест или расписание по понедельникам. Задание test идёт на Python 3.10 и 3.13: установка, ruff, быстрые тесты. Задание wheel собирает wheel, ставит его и запускает команду вдали от исходников. Задание quality, в main и по понедельникам, скачивает опубликованную модель и запускает медленные тесты" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/07/ru/ci-dark.png" width="760" alt="Рабочий процесс CI у пакета perevod. Его запускает пуш в main, пулл-реквест или расписание по понедельникам. Задание test идёт на Python 3.10 и 3.13: установка, ruff, быстрые тесты. Задание wheel собирает wheel, ставит его и запускает команду вдали от исходников. Задание quality, в main и по понедельникам, скачивает опубликованную модель и запускает медленные тесты" loading="lazy">

Задание `test` проверяет, работает ли код, на самом старом Python из обещанных и на самом новом. Для этого служит **матрица**: задание описано однажды, а выполняется по разу для каждого значения.

Перед тестами оно запускает ruff. Это линтер: он читает код, не выполняя его, и отмечает неиспользуемые импорты, неопределённые имена и погрешности стиля. Стоит ему найти хоть что-нибудь, и `ruff check .` проваливает всё задание.

Дополнительный индекс пакетов нужен для того, чтобы поставить сборку PyTorch под процессор. Обычный wheel для Linux тянет за собой библиотеки CUDA, около 3 ГБ загрузок на машину, у которой и видеокарты-то нет.

Задание `wheel` проверяет, работает ли то, что установят пользователи. Оно собирает wheel, ставит его и запускает установленную команду из `/tmp`, вдали от папки с исходниками, поэтому заметит и wheel, который не собирается или не ставится, и команду, которой нет на месте. Но ловит это задание меньше, чем кажется.

Из-за лёгкого `import perevod` из раздела 7 команда `perevod --version` загружает только `__init__.py` и `cli.py`. Если в wheel не попадёт файл с кодом модели или в зависимостях не окажется PyTorch, проверка всё равно пройдёт. Брешь закроет восьмой урок, где тесты будут запускаться на установленном wheel.

Задание `quality` проверяет, переводит ли опубликованная модель так же, как раньше. Медленные тесты оно запускает после каждого слияния, каждый понедельник, даже если ничего не изменилось, и на тех пулл-реквестах, которым кто-нибудь поставит метку `model`. (В нынешнем виде задание увидит метку только при следующем пуше в этот пулл-реквест, а на восьмом уроке станет запускаться, едва её поставят.)

Понедельничный запуск сторожит перемены, которые приходят снаружи. Новая версия PyTorch или `tokenizers` выходит без всякого нашего коммита, и если перевод с ней станет другим, мы узнаем об этом от эталонного теста.

Скачанная модель хранится между запусками в кэше. Ключ к нему вычисляют по `translator.py`, тому самому файлу, где записана ревизия модели, поэтому с новой ревизией начинается и новый кэш.

Проделаем задание `wheel` здесь, шаг за шагом. Сначала соберём wheel и вскроем его тем же способом, каким вскрывали sacreBLEU:

```python
!{sys.executable} -m pip wheel -q --no-deps --wheel-dir dist ./perevod
our_wheel = sorted(Path("dist").glob("perevod-*.whl"))[-1]
print(our_wheel.name)
for name in zipfile.ZipFile(our_wheel).namelist():
    print("  ", name)
```

<pre class="tfs-printed" markdown="0"><code>  Installing build dependencies ... done
  Getting requirements to build wheel ... done
  Preparing metadata (pyproject.toml) ... done
  Building wheel for perevod (pyproject.toml) ... done
perevod-0.1.0-py3-none-any.whl
   perevod/__init__.py
   perevod/cli.py
   perevod/config.py
   perevod/decoding.py
   perevod/model.py
   perevod/translator.py
   perevod-0.1.0.dist-info/METADATA
   perevod-0.1.0.dist-info/WHEEL
   perevod-0.1.0.dist-info/entry_points.txt
   perevod-0.1.0.dist-info/RECORD</code></pre>

Внутри код, метаданные, а в `entry_points.txt` — наша команда. Теперь поставим wheel в пустую папку, без зависимостей (в ноутбуке они уже есть), и импортируем perevod из `/tmp`:

```python
target = WORK_DIR / "clean-install"
shutil.rmtree(target, ignore_errors=True)
!{sys.executable} -m pip install -q --no-deps --target {target} {our_wheel}
check = subprocess.run([sys.executable, "-c", "import perevod; print(perevod.__file__)"],
                       cwd="/tmp", env=dict(os.environ, PYTHONPATH=str(target)),
                       capture_output=True, text=True, check=True)
print(check.stdout.strip())
```

<pre class="tfs-printed" markdown="0"><code>/kaggle/working/tfs/clean-install/perevod/__init__.py</code></pre>

Пакет, который сейчас сработал, приехал из wheel, а папка с исходниками осталась в стороне. На чём бы ни проходили тесты, пользователь получит именно его. Настоящие запуски рабочего процесса видны в репозитории курса на [странице Actions](https://github.com/mlsamurai/transformers-from-scratch/actions/workflows/perevod.yml), и красный крестик на пулл-реквесте означает там, что одно из трёх заданий что-то нашло.

## 13. Карточка, в которой модель не хвалят
{: id="13-a-model-card"}

[Митчелл с соавторами (2019)](https://doi.org/10.1145/3287560.3287596) предложили выпускать каждую модель вместе с коротким документом: что это такое, для чего она годится и для чего нет, на каких данных училась, как её оценивали и насколько меняется её качество в разных обстоятельствах, с которыми ей предстоит встретиться. Документ назвали **карточкой модели** (model card), а Hub сделал его файлом README в каждом репозитории с моделью.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/07/ru/card-light.png" width="760" alt="У карточки модели две части, для машин и для людей. Заголовок YAML с языком, лицензией, наборами данных, тегами и оценками в model-index предназначен для Hub, который строит по нему фильтры поиска и таблицу. Текст рассказывает людям, что это за модель, для чего она и для чего нет, на каких данных училась, как её оценили и где она ошибается" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/07/ru/card-dark.png" width="760" alt="У карточки модели две части, для машин и для людей. Заголовок YAML с языком, лицензией, наборами данных, тегами и оценками в model-index предназначен для Hub, который строит по нему фильтры поиска и таблицу. Текст рассказывает людям, что это за модель, для чего она и для чего нет, на каких данных училась, как её оценили и где она ошибается" loading="lazy">

Карточка хороша ровно настолько, насколько хороши её числа, а интереснее всего числа неудобные. Измерим четыре вещи. Первой идёт оценка на наших собственных тестовых данных, то самое число, которое есть в любой карточке:

```python
DATA_REVISION = "540be5b93bf77cd0846b02d55f2558a5596887a9"  # the test set of lessons 1-6
test_path = hf_hub_download("xmarva/tfs-tatoeba-en-ru", "data/test.parquet",
                            repo_type="dataset", revision=DATA_REVISION)
tatoeba = pd.read_parquet(test_path).sample(2_000, random_state=SEED)
start = time.perf_counter()
tatoeba["perevod"] = translator(list(tatoeba.en))
tatoeba_seconds = time.perf_counter() - start
chrf = sacrebleu.CHRF()
bleu = sacrebleu.BLEU()
tatoeba_chrf = chrf.corpus_score(list(tatoeba.perevod), [list(tatoeba.ru)])
tatoeba_bleu = bleu.corpus_score(list(tatoeba.perevod), [list(tatoeba.ru)])
print(f"Tatoeba test, {len(tatoeba)} sentences: chrF {tatoeba_chrf.score:.1f}, "
      f"BLEU {tatoeba_bleu.score:.1f}")
print(f"{len(tatoeba) / tatoeba_seconds:.0f} sentences per second on this CPU, beam of 4")
print(chrf.get_signature())
```

<pre class="tfs-printed" markdown="0"><code>Tatoeba test, 2000 sentences: chrF 61.1, BLEU 42.6
14 sentences per second on this CPU, beam of 4
nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0</code></pre>

Во-вторых, измерим, как модель справляется с текстами, к которым её не готовили. Предложения Tatoeba короткие и житейские, а новостной набор [WMT20](https://www.statmt.org/wmt20/translation-task.html) составлен из газетных текстов с длинными фразами, именами и числами. sacreBLEU скачивает его по названию. Хватит двухсот предложений, ведь каждое из них длинное:

```python
from sacrebleu.utils import get_reference_files, get_source_file

source_file = get_source_file("wmt20", "en-ru")
reference_file = get_reference_files("wmt20", "en-ru")[0]
news = pd.DataFrame({
    "en": Path(source_file).read_text(encoding="utf-8").splitlines(),
    "ru": Path(reference_file).read_text(encoding="utf-8").splitlines(),
})
news = news.sample(200, random_state=SEED)
news["perevod"] = translator(list(news.en))
news_chrf = chrf.corpus_score(list(news.perevod), [list(news.ru)])
print(f"WMT20 news, {len(news)} sentences: chrF {news_chrf.score:.1f}")
```

<pre class="tfs-printed" markdown="0"><code>WMT20 news, 200 sentences: chrF 25.8</code></pre>

В-третьих, выясним, где модель слабеет в собственных владениях. Разложим выборку из Tatoeba по длине английского предложения:

```python
tatoeba["words"] = tatoeba.en.str.split().str.len()
tatoeba["length"] = pd.cut(tatoeba.words, [0, 5, 8, 12, 100],
                           labels=["1–5 words", "6–8", "9–12", "13 and more"])
by_length = []
for length, group in tatoeba.groupby("length", observed=True):
    score = chrf.corpus_score(list(group.perevod), [list(group.ru)]).score
    by_length.append({"length": str(length), "sentences": len(group), "chrF": score})
by_length = pd.DataFrame(by_length)

fig, ax = plt.subplots(figsize=(8, 3))
labels = list(by_length.length) + ["WMT20 news"]
scores = list(by_length.chrF) + [news_chrf.score]
bars = ax.bar(labels, scores, color=[COLORS["data"]] * len(by_length) + [COLORS["dec"]])
ax.bar_label(bars, fmt="{:.1f}", padding=3, fontsize=9, color=COLORS["muted"])
ax.set_ylabel("chrF")
ax.set_title("chrF by sentence length on Tatoeba, and on news")
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/07/ru/output-04.png" alt="На длинных предложениях и на новостях chrF обваливается. До 12 слов оценка держится в пределах от 61,5 до 65,3, на 13 словах и больше падает до 40,7, а на новостях WMT20 до 25,8" loading="lazy">

До двенадцати слов оценка держится между 61 и 65, а на тринадцати и больше падает примерно до 41, и таких предложений 81. На этих числах и стоит предупреждение карточки о «длинных предложениях».

Четвёртая проверка касается давней слабости машинного перевода. По словам *my doctor* не понять, мужчина это или женщина, и английскому языку это не мешает. По-русски так не отделаешься: слово «врач» мужского рода, и если врач — женщина, сказать об этом должен глагол, «сказал**а**».

Подсказка на всё предложение одна: местоимение во второй половине. [Становски с соавторами (2019)](https://doi.org/10.18653/v1/P19-1164) собрали из подобных предложений целый тест, и Google Translate верно выбрал род в русском переводе в 37,7 % случаев. Наша проба маленькая и грубая: одно предложение, двенадцать профессий, оба местоимения.

```python
PROFESSIONS = ["doctor", "teacher", "lawyer", "engineer", "nurse", "scientist",
               "programmer", "translator", "neighbor", "boss", "director", "student"]
rows = []
for profession in PROFESSIONS:
    for pronoun in ["she", "he"]:
        sentence = f"My {profession} said {pronoun} was tired."
        translation = translator(sentence)
        rows.append({"profession": profession, "pronoun": pronoun, "perevod": translation})
gender = pd.DataFrame(rows)
gender["feminine verb"] = gender.perevod.str.contains("сказала")
for pronoun in ["she", "he"]:
    share = gender[gender.pronoun == pronoun]["feminine verb"].mean()
    print(f"'{pronoun} was tired': feminine 'сказала' in {share:.0%} of translations")
display(table(gender[gender.pronoun == "she"][["profession", "perevod"]]))
```

<pre class="tfs-printed" markdown="0"><code>&#x27;she was tired&#x27;: feminine &#x27;сказала&#x27; in 8% of translations
&#x27;he was tired&#x27;: feminine &#x27;сказала&#x27; in 17% of translations</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">profession</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">perevod</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">doctor</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой врач сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой учитель сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lawyer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой адвокат сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">engineer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой инженер сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">nurse</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Моя медсестра сказала, что устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scientist</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой учёный сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">programmer</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой программист сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">translator</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой переводчик сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">neighbor</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой сосед сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">boss</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой начальник сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">director</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой директор сказал, что она устала.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">student</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мой студент сказал, что она устала.</td></tr></tbody></table></div>

<p class="takeaway" markdown="1">Местоимение модель пропускает мимо ушей: с *he* глагол стоит в женском роде в двух переводах из двенадцати, то есть чаще, чем с *she*.</p>

Глагол слушается профессии. У врача и инженера он мужского рода, что бы ни говорило предложение, у медсестры женского, потому что женского рода само слово «медсестра».

По-русски всё это грамотно, в том-то и беда. «Мой врач сказал, что она устала» читается так, будто врач-мужчина рассказал о какой-то другой, уставшей женщине, а английское предложение на такое прочтение едва ли наводит.

Виноваты, скорее всего, данные: врачи-мужчины в них, вероятно, попадаются чаще, чем врачи-женщины. Ту же закономерность Становски с соавторами нашли и у коммерческих систем.

Теперь сама карточка. Заголовок на YAML предназначен для Hub, и в `model-index` оценки записаны так, чтобы он сделал из них таблицу на странице модели<sup class="cite">[<a href="#ref-2" id="cite-5" data-ref="2" aria-label="Источник 2: Hugging Face: model cards and their metadata, downloading at a revision.">2</a>]</sup>. Дальше идёт текст с теми же разделами, что у Митчелл с соавторами, а измерения в него подставляет код:

```python
she = gender[gender.pronoun == "she"]["feminine verb"].mean()
n_parameters = 0
for parameter in translator.model.parameters():
    n_parameters += parameter.numel()
length_lines = []
for row in by_length.itertuples():
    length_lines.append(f"| {row.length} | {row.sentences} | {row.chrF:.1f} |")
length_table = "\n".join(length_lines)

CARD = f"""---
language: [en, ru]
license: cc-by-2.0
library_name: perevod
pipeline_tag: translation
tags: [translation, transformer, from-scratch]
datasets: [xmarva/tfs-tatoeba-en-ru]
model-index:
- name: perevod-en-ru
  results:
  - task: {{type: translation, name: English to Russian}}
    dataset: {{type: tatoeba, name: Tatoeba test, sample of {len(tatoeba)} pairs}}
    metrics:
    - {{type: chrf, value: {tatoeba_chrf.score:.1f}, name: chrF}}
    - {{type: bleu, value: {tatoeba_bleu.score:.1f}, name: BLEU}}
  - task: {{type: translation, name: English to Russian}}
    dataset: {{type: wmt20, name: WMT20 news, sample of {len(news)} sentences}}
    metrics:
    - {{type: chrf, value: {news_chrf.score:.1f}, name: chrF}}
---
"""
```

```python
CARD += f"""
# perevod-en-ru: a small English→Russian Transformer

## Model details

An encoder–decoder Transformer with {n_parameters:,} parameters, built from scratch in
the course [Transformers: from scratch to production][course]: lesson 5's design
(pre-norm with RMSNorm, SwiGLU, RoPE) with lesson 6's tuned hyperparameters. Run it with
the package [perevod][package]: `perevod "I think, therefore I am."`

## Intended use

Short, everyday English sentences, and learning how translation models work. It is a course
model: small enough to train on a free GPU and read in full.

## Out of scope

Anything that matters. News, documents, legal or medical text, long sentences: see the
evaluation.

## Training data

About half a million English–Russian sentence pairs from [Tatoeba](https://tatoeba.org)
(dataset `xmarva/tfs-tatoeba-en-ru`): short sentences written by volunteers for language
learners.

## Evaluation

chrF and BLEU with sacreBLEU (`{chrf.get_signature()}`), beam search with 4 hypotheses.

| test set | chrF |
|---|---|
| Tatoeba, {len(tatoeba)} sentences | {tatoeba_chrf.score:.1f} |
| WMT20 news, {len(news)} sentences | {news_chrf.score:.1f} |

By the length of the English sentence, on the Tatoeba sample:

| length | sentences | chrF |
|---|---|---|
{length_table}

## Limitations and biases

The model's quality falls quickly outside short everyday sentences: on news it loses
more than half of its chrF and often writes fluent Russian unrelated to the source.

Gender: in "My doctor said she was tired" and eleven variants with other professions, the
Russian verb is feminine in {she:.0%} of translations; the model follows the profession's
stereotypical gender, not the pronoun.

An empty input makes the model write a sentence; the package returns an empty translation
instead. Inputs longer than 256 tokens are cut, with a warning.

[course]: https://github.com/mlsamurai/transformers-from-scratch
[package]: https://github.com/mlsamurai/transformers-from-scratch/tree/main/perevod
"""
Path("perevod-en-ru-README.md").write_text(CARD, encoding="utf-8")
print(CARD)
```

<pre class="tfs-printed" markdown="0"><code>---
language: [en, ru]
license: cc-by-2.0
library_name: perevod
pipeline_tag: translation
tags: [translation, transformer, from-scratch]
datasets: [xmarva/tfs-tatoeba-en-ru]
model-index:
- name: perevod-en-ru
  results:
  - task: {type: translation, name: English to Russian}
    dataset: {type: tatoeba, name: Tatoeba test, sample of 2000 pairs}
    metrics:
    - {type: chrf, value: 61.1, name: chrF}
    - {type: bleu, value: 42.6, name: BLEU}
  - task: {type: translation, name: English to Russian}
    dataset: {type: wmt20, name: WMT20 news, sample of 200 sentences}
    metrics:
    - {type: chrf, value: 25.8, name: chrF}
---

# perevod-en-ru: a small English→Russian Transformer

## Model details

An encoder–decoder Transformer with 9,602,304 parameters, built from scratch in
the course [Transformers: from scratch to production][course]: lesson 5&#x27;s design
(pre-norm with RMSNorm, SwiGLU, RoPE) with lesson 6&#x27;s tuned hyperparameters. Run it with
the package [perevod][package]: `perevod &quot;I think, therefore I am.&quot;`

## Intended use

Short, everyday English sentences, and learning how translation models work. It is a course
model: small enough to train on a free GPU and read in full.

## Out of scope

Anything that matters. News, documents, legal or medical text, long sentences: see the
evaluation.

## Training data

About half a million English–Russian sentence pairs from [Tatoeba](https://tatoeba.org)
(dataset `xmarva/tfs-tatoeba-en-ru`): short sentences written by volunteers for language
learners.

## Evaluation

chrF and BLEU with sacreBLEU (`nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`), beam search with 4 hypotheses.

| test set | chrF |
|---|---|
| Tatoeba, 2000 sentences | 61.1 |
| WMT20 news, 200 sentences | 25.8 |

By the length of the English sentence, on the Tatoeba sample:

| length | sentences | chrF |
|---|---|---|
| 1–5 words | 792 | 63.8 |
| 6–8 | 881 | 65.3 |
| 9–12 | 246 | 61.5 |
| 13 and more | 81 | 40.7 |

## Limitations and biases

The model&#x27;s quality falls quickly outside short everyday sentences: on news it loses
more than half of its chrF and often writes fluent Russian unrelated to the source.

Gender: in &quot;My doctor said she was tired&quot; and eleven variants with other professions, the
Russian verb is feminine in 8% of translations; the model follows the profession&#x27;s
stereotypical gender, not the pronoun.

An empty input makes the model write a sentence; the package returns an empty translation
instead. Inputs longer than 256 tokens are cut, with a warning.

[course]: https://github.com/mlsamurai/transformers-from-scratch
[package]: https://github.com/mlsamurai/transformers-from-scratch/tree/main/perevod</code></pre>

Заметьте, чего в карточке нет: слов о том, что модель хорошая. Там сказано, где она пригодна и где нет, и рядом с каждым утверждением стоит измерение, чтобы читатель решил сам для своего случая. В этом и состоит мысль Митчелл с соавторами: спрашивая, хороша ли модель, надо обязательно договаривать, для чего.

Лицензия в карточке — CC BY 2.0, хотя у пакета MIT. Веса наследуют лицензию предложений Tatoeba, на которых учились, а у кода, который их запускает, лицензия своя. Модель и пакет вокруг неё лицензируют порознь.

## 14. Выпускаем в свет
{: id="14-release"}

Выпуск связывает одним именем три вещи: код, модель и карточку, которая её описывает. За модель отвечает репозиторий `xmarva/perevod-en-ru`. В нём лежат веса шестого урока со всем, что нужно для работы, так что модель целиком умещается в одну ревизию одного репозитория. Если есть токен, ноутбук опубликует такой же под вашим именем:

```python
from perevod.config import GenerationConfig, ModelConfig

release = WORK_DIR / "perevod-en-ru"
release.mkdir(exist_ok=True)
shutil.copy(hf_hub_download(LESSON6, "model.safetensors"), release / "model.safetensors")
shutil.copy(TOKENIZER, release / "tokenizer.json")
release_config = ModelConfig.from_dict(lesson6_config)
(release / "config.json").write_text(json.dumps(release_config.to_dict(), indent=2) + "\n")
(release / "generation_config.json").write_text(
    json.dumps(GenerationConfig().to_dict(), indent=2) + "\n")
(release / "README.md").write_text(CARD, encoding="utf-8")
print(sorted(path.name for path in release.iterdir()))

HUB_USER = os.environ.get("TFS_HUB_USER")
hf_token = env.secret("HF_TOKEN")
if HUB_USER and hf_token:
    api = HfApi(token=hf_token)
    repo_id = f"{HUB_USER}/perevod-en-ru"
    api.create_repo(repo_id, exist_ok=True)
    commit = api.upload_folder(folder_path=str(release), repo_id=repo_id)
    print("published", commit.oid)
else:
    print("not publishing; the course's copy is xmarva/perevod-en-ru")
```

<pre class="tfs-printed" markdown="0"><code>[&#x27;README.md&#x27;, &#x27;config.json&#x27;, &#x27;generation_config.json&#x27;, &#x27;model.safetensors&#x27;, &#x27;tokenizer.json&#x27;]
not publishing; the course&#x27;s copy is xmarva/perevod-en-ru</code></pre>

За пакет отвечает номер версии. Он следует [семантическому версионированию](https://semver.org/spec/v2.0.0.html) (SemVer) и записывается как MAJOR.MINOR.PATCH. Исправленный баг увеличивает последнее число, и выходит патч. Новая возможность увеличивает среднее, и такая версия называется минорной. А изменение, которое ломает то, на что люди полагались, увеличивает первое число, и версия становится мажорной.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Весь вопрос в том, что значит «ломает», когда речь о переводчике, и у нас на этот счёт твёрдое мнение: новой модели по умолчанию полагается мажорная версия. В API ничего не изменится, но у всякого, кто хранил переводы или подстраивал под них свой конвейер, результаты станут другими, а для него это и значит «сломалось».
</div>

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/07/ru/versions-light.png" width="760" alt="Версия пакета и коммит модели меняются порознь. За исправленный баг полагается патч, за новый параметр минорная версия, а за новую модель по умолчанию, которая меняет переводы, мажорная. Модель закреплена коммитом своего репозитория, поэтому исправленная карточка ничьих переводов не меняет" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/07/ru/versions-dark.png" width="760" alt="Версия пакета и коммит модели меняются порознь. За исправленный баг полагается патч, за новый параметр минорная версия, а за новую модель по умолчанию, которая меняет переводы, мажорная. Модель закреплена коммитом своего репозитория, поэтому исправленная карточка ничьих переводов не меняет" loading="lazy">

Развели их нарочно. Карточку на Hub можно завтра же исправить новым коммитом, и ничей перевод не изменится, ведь perevod 0.1.0 просит тот коммит, с которым его проверяли.

Пока версия начинается с 0, SemVer разрешает менять что угодно и когда угодно. Мы всё же будем держаться описанных выше правил, потому что оговорок мелким шрифтом пользователи не читают.

На деле выпуск сводится к нескольким коротким шагам, и порядок их важен. Загрузите модель на Hub и запомните коммит, который вернула загрузка.

Впишите этот коммит в `REVISION` в файле `translator.py` (а в `MODEL` — свой репозиторий, если публикуете собственную копию) и запишите с этой моделью эталонный файл. Поднимите номер версии, сделайте коммит, потом поставьте на него тег и отправьте тег на сервер: `git tag perevod-v0.1.0 && git push origin perevod-v0.1.0`.

Есть у нас и слабое место. Версия записана дважды, в `pyproject.toml` и в `__init__.py`, а тест версии сличает команду только с одной из этих записей. Если они разойдутся, никто не заметит. Восьмой урок оставит версию в одном месте.

На PyPI пакета perevod нет. Имя там свободно, но учебному пакету занимать его не к лицу. Чтобы опубликовать свой, понадобятся ещё два шага. Команда `python -m build` соберёт wheel и архив с исходниками, а загрузит их `twine upload dist/*` или доверенная публикация PyPI (trusted publishing) из рабочего процесса GitHub.

Следующие уроки поставят из репозитория курса именно эту версию, по её тегу:

```bash
pip install "perevod @ git+https://github.com/mlsamurai/transformers-from-scratch@perevod-v0.1.0#subdirectory=perevod" "tokenizers<1"
```

Приписка `tokenizers<1` появилась позже самого урока. В разделе 4 мы оставили зависимости без верхних границ, и в декабре 2026 года пришёл счёт: в `tokenizers` 1.0 методы, которые вызывает perevod, переехали в другой класс, и в ближайший понедельник проверка из раздела 12 покраснела. В ветке `main` пакет уже ладит с обеими версиями, но выпущенную 0.1.0 задним числом не исправишь, поэтому библиотеку постарше приходится просить самим.

На восьмом уроке мы спрячем пакет за HTTP API и измерим, быстро ли он отвечает, когда спрашивают сразу многие. Часть ответа вы уже видели в разделе 9, когда команда больше двух секунд ждала PyTorch.

## Источники
{: id="references"}

1. {:#ref-1} Pimentel, J. F., Murta, L., Braganholo, V., Freire, J. (2019). [A Large-scale Study about Quality and Reproducibility of Jupyter Notebooks](https://doi.org/10.1109/MSR.2019.00077). MSR. *1 159 166 ноутбуков; без ошибок выполнились 24,11 %, воспроизвелись 4,03 %.* <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Hugging Face: [карточки моделей и их метаданные](https://huggingface.co/docs/hub/model-cards), [загрузка по ревизии](https://huggingface.co/docs/huggingface_hub/en/guides/download). <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} [PEP 621](https://peps.python.org/pep-0621/) (метаданные проекта), [PEP 517](https://peps.python.org/pep-0517/) (сборщики), [PEP 562](https://peps.python.org/pep-0562/) (`__getattr__` у модуля). <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} GitHub: [оплата Actions для публичных репозиториев](https://docs.github.com/en/billing/concepts/product-billing/github-actions), [задания с матрицей](https://docs.github.com/en/actions/how-tos/write-workflows/choose-what-workflows-do/run-job-variations). <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Sculley, D. et al. (2015). [Hidden Technical Debt in Machine Learning Systems](https://proceedings.neurips.cc/paper_files/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html). NeurIPS.
6. {:#ref-6} Mitchell, M. et al. (2019). [Model Cards for Model Reporting](https://doi.org/10.1145/3287560.3287596). FAT*.
7. {:#ref-7} Stanovsky, G., Smith, N. A., Zettlemoyer, L. (2019). [Evaluating Gender Bias in Machine Translation](https://doi.org/10.18653/v1/P19-1164). ACL.
8. {:#ref-8} DeMillo, R. A., Lipton, R. J., Sayward, F. G. (1978). [Hints on Test Data Selection: Help for the Practicing Programmer](https://doi.org/10.1109/C-M.1978.218136). IEEE Computer. *Идея мутационного тестирования.*
9. {:#ref-9} Barrault, L. et al. (2020). [Findings of the 2020 Conference on Machine Translation (WMT20)](https://aclanthology.org/2020.wmt-1.1/). *Новостной тестовый набор.*
10. {:#ref-10} Python Packaging User Guide: [src layout vs flat layout](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/), [спецификация pyproject.toml](https://packaging.python.org/en/latest/specifications/pyproject-toml/), [точки входа](https://packaging.python.org/en/latest/specifications/entry-points/).
11. {:#ref-11} [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html).
12. {:#ref-12} [документация pytest](https://docs.pytest.org/): фикстуры, `capsys`, `monkeypatch`, метки.
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformers-from-scratch-06-sweeps/">← Урок 6. Подбираем гиперпараметры за час бесплатной видеокарты</a> <a href="/blog/2026/transformers-from-scratch-08-serving/">Урок 8. Превращаем трансформер в сервис на FastAPI →</a></p>

{% endraw %}
