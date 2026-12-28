---
layout: post
lang: ru
permalink: /ru/blog/2026/transformers-from-scratch-09-docker/
title: "Образ Docker, который запустится и через год"
date: 2025-12-31 18:00:00
last_updated: 2026-11-02
description: "Как выпустить модель, которая через год заработает так же. Lock-файл с хешами, две сборки, одинаковые до байта, публикация в GHCR и ONNX в браузере"
tags: [transformers-from-scratch, docker, reproducibility, onnx, mlops]
categories: [machine-learning, system-design]
thumbnail: /assets/posts/tfs/09/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/tfs/09/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Трансформеры с нуля до продакшена</strong> · урок 9 из 10 · <a href="/teaching/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformers-from-scratch-09-reproducible-docker">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformers-from-scratch/blob/main/notebooks/colab/09_docker.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformers-from-scratch">код на GitHub</a></p>

16 июня 2024 года вышел NumPy 2.0.0, и код, к которому никто не прикасался, начал падать. Модель на PyTorch 2.3.1, которая ещё накануне исправно запускалась, теперь печатала при импорте вот это и останавливалась <sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: NumPy 2.0.0 release notes, and the error in practice: PyTorch issue #129310.">1</a>]</sup>:

```
A module that was compiled using NumPy 1.x cannot be run in
NumPy 2.0.0 as it may crash. To support both 1.x and 2.x
versions of NumPy, modules must be compiled with NumPy 2.0.
Some module may need to rebuild instead e.g. with 'pybind11>=2.12'.
```

В самих проектах не изменилось ни строчки. В их требованиях стояло `numpy` или `numpy>=1.24`, и самым новым из подходящих NumPy в то воскресенье вдруг оказалась другая программа.

Предупреждение висело на виду, в описании выпуска: пакеты, «собранные под NumPy 1.xx, с NumPy 2.0 работать не будут» <sup class="cite">[<a href="#ref-1" id="cite-2" data-ref="1" aria-label="Источник 1: NumPy 2.0.0 release notes, and the error in practice: PyTorch issue #129310.">1</a>]</sup>. PyTorch подтянулся через пять недель, в версии 2.4.0, а все, кому довелось в этом промежутке переустанавливать пакеты, узнали, из чего на самом деле сделана их модель.

Сделана она далеко не из одних весов. Когда perevod (так мы назвали пакет с нашим переводчиком) переводит предложение, вместе с 38 МБ его весов трудятся код пакета, три дюжины пакетов Python, сам Python, системные библиотеки, без которых не обойтись ни Python, ни PyTorch, и процессор.

Замените любую из этих частей, и программа станет другой. Переводить она может по-прежнему, может иначе, а может и вовсе не запуститься.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/09/ru/hero-light.png" width="760" alt="Что работает, когда perevod переводит, и чем закреплена каждая часть. За веса отвечает коммит модели, за код тег git, за пакеты Python lock-файл с хешами, за Python и библиотеки Debian дайджест базового образа, за саму сборку закреплённый BuildKit и время коммита. А процессор не закрепит ни один образ" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/09/ru/hero-dark.png" width="760" alt="Что работает, когда perevod переводит, и чем закреплена каждая часть. За веса отвечает коммит модели, за код тег git, за пакеты Python lock-файл с хешами, за Python и библиотеки Debian дайджест базового образа, за саму сборку закреплённый BuildKit и время коммита. А процессор не закрепит ни один образ" loading="lazy">

На этом уроке мы закрепим в этой стопке всё, кроме процессора, и сложим её в один образ Docker. Сколько раз его ни собирай, он выйдет одинаковым до последнего байта, поэтому любой сможет убедиться, что внутри тот самый код, который лежит у всех на виду.

Потом мы разберём образ на части безо всякого Docker и запустим из него модель. А под конец выпустим её ещё раз, совсем иначе: на бесплатной странице, которая переводит прямо в браузере, на устройстве самого посетителя.

**Что мы сделаем**

1. Увидим, как один список требований в три разных дня превращается в три разные программы.
2. Заморозим его в lock-файле с хешами и посмотрим, как pip отвергнет файл, чей хеш не сошёлся.
3. Разберём вручную образ контейнера: реестр, манифесты, слои и дайджесты, то есть хеши, которые служат именами.
4. Выясним, почему две сборки одного Dockerfile выходят разными, и уберём причины одну за другой.
5. Напишем Dockerfile для perevod и задание GitHub Actions, которое собирает образ дважды и публикует его.
6. Скачаем опубликованный образ без Docker, запустим из него модель и сверим её веса.
7. Экспортируем модель в ONNX и поселим в браузере, на бесплатном Hugging Face Space.

**Что понадобится**: обычный процессор, как в седьмом и восьмом уроках. Docker ставить не нужно. Ни в Kaggle, ни в Colab его нет, и ноутбук проделает всю его работу вручную, а лучшего способа понять, что такое образ, как выясняется, и не найти.

Ноутбук скачает опубликованный образ, примерно 365 МБ, и управится за несколько минут. Если же Docker у вас на компьютере есть, вы найдёте в уроке и команды, которые собирают образ и запускают его.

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
import gzip
import hashlib
import io
import json
import math
import os
import py_compile
import shutil
import tarfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import torch
from huggingface_hub import hf_hub_download

print("Python", sys.version.split()[0], "on", os.uname().machine)
```

<pre class="tfs-printed" markdown="0"><code>Python 3.13.15 on x86_64</code></pre>

## 1. Как один список превратился в три программы
{: id="1-one-requirements-list-three-programs"}

Начнём с того perevod, каким его выпустил восьмой урок, с версии 0.2.0. Возьмём тег этого выпуска, а из всего репозитория курса одну только папку `perevod/`.

```python
REPO = WORK_DIR / "course"
shutil.rmtree(REPO, ignore_errors=True)
URL = "https://github.com/mlsamurai/transformers-from-scratch"
QUIET = ["-c", "advice.detachedHead=false"]
subprocess.run(["git", *QUIET, "clone", "-q", "--depth", "1", "--branch", "perevod-v0.2.0",
                "--filter=blob:none", "--sparse", URL, str(REPO)], check=True)
subprocess.run(["git", "sparse-checkout", "set", "perevod"], cwd=REPO, check=True)
os.chdir(REPO)


def write(path, text):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text.lstrip("\n"), encoding="utf-8")


def replace(path, old, new):
    text = Path(path).read_text(encoding="utf-8")
    assert text.count(old) == 1, old
    Path(path).write_text(text.replace(old, new), encoding="utf-8")


print(Path("perevod/pyproject.toml").read_text().split("[project.scripts]")[0])
```

<pre class="tfs-printed" markdown="0"><code>[project]
name = &quot;perevod&quot;
dynamic = [&quot;version&quot;]  # read from src/perevod/__init__.py, see [tool.hatch.version]
description = &quot;English-to-Russian translation with a small Transformer built from scratch&quot;
readme = &quot;README.md&quot;
license = &quot;MIT&quot;
requires-python = &quot;&gt;=3.10&quot;
dependencies = [
    &quot;torch&gt;=2.1&quot;,
    &quot;tokenizers&gt;=0.15&quot;,
    &quot;huggingface_hub&gt;=0.20&quot;,
    &quot;safetensors&gt;=0.4&quot;,
]

[project.optional-dependencies]
serve = [&quot;fastapi&gt;=0.110&quot;, &quot;uvicorn&gt;=0.29&quot;]
demo = [&quot;fastapi&gt;=0.110&quot;, &quot;uvicorn&gt;=0.29&quot;, &quot;gradio&gt;=4.40&quot;]
test = [&quot;pytest&gt;=8&quot;, &quot;ruff&gt;=0.6&quot;, &quot;sacrebleu&gt;=2.4&quot;, &quot;pandas&gt;=2.0&quot;, &quot;pyarrow&gt;=14&quot;,
        &quot;fastapi&gt;=0.110&quot;, &quot;httpx&gt;=0.27&quot;]</code></pre>

Зависимости в нём заданы диапазонами: `torch>=2.1` значит «любой PyTorch начиная с 2.1». Для пакета, который люди ставят себе, так и надо. perevod обязан ужиться со всем, что у них уже стоит, и руководство Python Packaging User Guide называет точные версии в таком пакете «чрезмерным ограничением»<sup class="cite">[<a href="#ref-2" id="cite-3" data-ref="2" aria-label="Источник 2: Python Packaging User Guide: installrequires vs requirements files.">2</a>]</sup>. Но диапазон — это вопрос, а отвечает на него pip, и отвечает в день установки.

Спросить можно и задним числом. [uv](https://docs.astral.sh/uv/), быстрая замена pip, написанная на Rust, умеет подбирать версии так, будто на дворе более ранний день: с параметром `--exclude-newer` она в упор не видит файлов, загруженных позже указанной даты.

Вот какие версии достались бы perevod вместе с дополнением для сервера за год до этого урока, за полгода и в тот день, когда мы составили его lock-файл:

```python
!{sys.executable} -m pip install -q uv==0.12.24
UV = [sys.executable, "-m", "uv"]


def resolve(day):
    command = [*UV, "pip", "compile", "perevod/pyproject.toml", "--extra", "serve",
               "--python-version", "3.12", "--python-platform", "x86_64-manylinux_2_28",
               "--torch-backend", "cpu", "--exclude-newer", day,
               "--no-header", "--no-annotate", "--quiet"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    versions = {}
    for line in result.stdout.splitlines():
        name, version = line.split("==")
        versions[name] = version
    return versions


DAYS = ["2025-10-27T00:00:00Z", "2026-04-27T00:00:00Z", "2026-10-27T00:00:00Z"]
resolved = {}
for day in DAYS:
    resolved[day[:10]] = resolve(day)

DIRECT = ["torch", "tokenizers", "huggingface-hub", "safetensors", "fastapi", "uvicorn"]
rows = []
for name in DIRECT:
    row = {"package": name}
    for day, versions in resolved.items():
        row[day] = versions[name]
    rows.append(row)
display(table(pd.DataFrame(rows)))

first, last = resolved["2025-10-27"], resolved["2026-10-27"]
changed = []
for name in first:
    if name in last and first[name] != last[name]:
        changed.append(name)
print(len(first), "packages a year ago,", len(last), "on the release day")
print(len(changed), "packages installed on both days, at different versions")
print("gone:", sorted(set(first) - set(last)))
print("new: ", sorted(set(last) - set(first)))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">package</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">2025-10-27</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">2026-04-27</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">2026-10-27</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">torch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2.9.0+cpu</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2.10.0+cpu</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2.14.1+cpu</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">tokenizers</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.22.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.22.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.23.3</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">huggingface-hub</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.36.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1.12.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">2.3.0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">safetensors</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.6.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.7.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.8.0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">fastapi</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.120.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.136.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.162.0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">uvicorn</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.38.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.46.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">0.54.0</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>34 packages a year ago, 33 on the release day
24 packages installed on both days, at different versions
gone: [&#x27;certifi&#x27;, &#x27;charset-normalizer&#x27;, &#x27;requests&#x27;, &#x27;sniffio&#x27;, &#x27;urllib3&#x27;]
new:  [&#x27;httpcore2&#x27;, &#x27;httpx2&#x27;, &#x27;opentelemetry-api&#x27;, &#x27;truststore&#x27;]</code></pre>

<p class="takeaway" markdown="1">Один `pyproject.toml`, а программ три: из пакетов, которые ставились и год назад, и в день выпуска, версию сменили 24.</p>

PyTorch за год ушёл на несколько выпусков вперёд, и в каждом менялись вычислительные ядра, значения по умолчанию и предупреждения. А huggingface-hub, через который скачивается модель, успел дважды сменить мажорную версию.

И это только те пакеты, которые perevod называет по имени. Из тех, что приходят за ними следом, версию сменило большинство, а кое-что подменили целиком, например одну библиотеку для HTTP другой. Ошибки здесь нет никакой: диапазон ровно об этом и просит.

Библиотека на такое и рассчитана, а сервис играет в лотерею. Сервер, который вы проверяете сегодня, и тот же сервер, перезапущенный через месяц, установят разный код. Дональд Стаффт, много лет сопровождавший pip и PyPI, провёл границу ещё в 2013 году<sup class="cite">[<a href="#ref-3" id="cite-4" data-ref="3" aria-label="Источник 3: Stufft, D. (2013). setup.py vs requirements.txt. Abstract and concrete dependencies.">3</a>]</sup>:

<blockquote class="pull" markdown="1">
Библиотеке обычно нужны широкие, открытые сверху диапазоны версий, а приложению — совершенно определённые зависимости.

<cite>Дональд Стаффт</cite>
</blockquote>

perevod у нас и библиотека, и приложение. Для тех, кто ставит его как библиотеку, в `pyproject.toml` остаются диапазоны, а сервис разворачивают по второму файлу, где закреплён каждый пакет. Такой файл называют **lock-файлом** (lock file).

## 2. Lock-файл с хешами
{: id="2-a-lock-file-with-hashes"}

Сначала поправка, которую нам подсказал сам образ. На рабочем компьютере NumPy непременно притащит с собой какой-нибудь другой пакет, а в образе лежит только то, о чём просит perevod, и NumPy там не нашлось. PyTorch пробует импортировать его при загрузке и, оставшись ни с чем, печатает `Failed to initialize NumPy: No module named 'numpy'`. Сам perevod к NumPy не обращается, так что ничего не ломается. Но сервер, который начинает работу с предупреждения, приучает людей предупреждений не замечать, поэтому теперь perevod просит NumPy явно:

```python
replace("perevod/pyproject.toml", '    "safetensors>=0.4",\n',
        '    "safetensors>=0.4",\n'
        '    "numpy>=1.24",  # perevod doesn\'t use it, '
        'but PyTorch warns on import without it\n')
```

Можно браться за lock-файл. Команда `uv pip compile` один раз подбирает версии и записывает ответ, по одной точной версии на пакет. Нам понадобятся три параметра:

- `--universal` составляет один файл на все платформы. Там, где ответ зависит от платформы, в строке стоит условие, например `; sys_platform == 'win32'`, и чужие строки pip пропускает.
- `--torch-backend cpu` берёт из собственного индекса PyTorch сборку, которой видеокарта не нужна. Обычный wheel (готовый к установке пакет) для Linux на PyPI собран с CUDA и тащит за собой библиотеки NVIDIA: для torch 2.14.1 это около 3 ГБ загрузок против 196 МБ у сборки для процессора. Серверу-переводчику без видеокарты весь этот груз ни к чему.
- `--generate-hashes` записывает рядом с каждой версией sha256 всех файлов, из которых её разрешено ставить.

Ради урока добавим и четвёртый, `--exclude-newer`, с датой, когда составляли lock-файл для perevod 0.3. С ним ноутбук получит тот же ответ, даже если вы запустите его через год.

```python
LOCKED_ON = "2026-10-27T12:00:00Z"  # the day perevod 0.3's lock was made
COMPILE = [*UV, "pip", "compile", "--universal", "--python-version", "3.12",
           "--generate-hashes", "--exclude-newer", LOCKED_ON, "--quiet"]
subprocess.run([*COMPILE, "pyproject.toml", "--extra", "serve", "--torch-backend", "cpu",
                "-o", "requirements.lock"], cwd="perevod", check=True)

lock = Path("perevod/requirements.lock").read_text()
pins = []
for line in lock.splitlines():
    if "==" in line and not line.startswith((" ", "#")):
        pins.append(line.rstrip(" \\"))
print(len(pins), "pinned lines,", lock.count("--hash=sha256:"), "hashes")
for pin in pins:
    if pin.startswith(("torch==", "numpy==", "huggingface-hub==")):
        print(pin)
```

<pre class="tfs-printed" markdown="0"><code>37 pinned lines, 582 hashes
huggingface-hub==2.3.0
numpy==2.5.4
torch==2.14.1 ; sys_platform == &#x27;darwin&#x27;
torch==2.14.1+cpu ; sys_platform != &#x27;darwin&#x27;</code></pre>

PyTorch занял в этом файле две строки. Для macOS wheel на PyPI и так собран без CUDA, а сборки `+cpu` под эту систему в индексе PyTorch нет. Поэтому macOS достаётся обычный wheel, а всем остальным сборка `+cpu`.

Без хешей lock-файл остался бы списком версий, а версия — всего лишь имя. Какие байты за этим именем стоят, решает тот, кто распоряжается индексом, его зеркалом или прокси-сервером где-нибудь на полпути к вам.

Хеш вычислен из самих байтов, и подменить их незаметно уже не выйдет. Если хеш есть в каждой строке, pip переходит в режим проверки, где «хеши обязательны для *всех* требований», и любой скачанный файл должен совпасть с одним из них <sup class="cite">[<a href="#ref-4" id="cite-5" data-ref="4" aria-label="Источник 4: pip: secure installs and hash-checking mode; uv: uv pip compile and using uv with PyTorch.">4</a>]</sup>.

Испытаем это на маленьком пакете из lock-файла. Возьмём h11, библиотеку HTTP/1.1, которой пользуется сервер, и сначала скачаем её в точности так, как записано:

```python
lines = lock.splitlines()
start = 0
for k, line in enumerate(lines):
    if line.startswith("h11=="):
        start = k
entry = [lines[start]]
for line in lines[start + 1:]:
    if not line.startswith("    --hash"):
        break
    entry.append(line)
good = "\n".join(entry).rstrip(" \\") + "\n"
print(good)

PIP_DOWNLOAD = [sys.executable, "-m", "pip", "download", "--no-deps", "--require-hashes",
                "--no-color", "--disable-pip-version-check"]
shutil.rmtree(WORK_DIR / "downloads", ignore_errors=True)
Path(WORK_DIR / "good.txt").write_text(good)
subprocess.run([*PIP_DOWNLOAD, "-q", "-d", str(WORK_DIR / "downloads"),
                "-r", str(WORK_DIR / "good.txt")], check=True)
for path in sorted((WORK_DIR / "downloads").glob("h11-*")):
    print(path.name, "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest())
```

<pre class="tfs-printed" markdown="0"><code>h11==0.16.0 \
    --hash=sha256:4e35b956cf45792e4caa5885e69fba00bdbc6ffafbfa020300e549b208ee5ff1 \
    --hash=sha256:63cf8bbe7522de3bf65932fda1d9c2772064ffb3dae62d55932da54b31cb6c86

h11-0.16.0-py3-none-any.whl sha256:63cf8bbe7522de3bf65932fda1d9c2772064ffb3dae62d55932da54b31cb6c86</code></pre>

Хеш скачанного файла нашёлся среди записанных. Теперь испортим в каждом хеше последнюю шестнадцатеричную цифру. Ровно это увидел бы pip, если бы кто-нибудь подменил файл, стоящий за версией:

```python
bad_lines = []
for line in good.splitlines():
    if "--hash=sha256:" in line:
        digest = line.split("sha256:")[1][:64]
        last = "1" if digest[-1] == "0" else "0"
        line = line.replace(digest, digest[:-1] + last)
    bad_lines.append(line)
Path(WORK_DIR / "bad.txt").write_text("\n".join(bad_lines) + "\n")
shutil.rmtree(WORK_DIR / "tampered", ignore_errors=True)
result = subprocess.run([*PIP_DOWNLOAD, "-d", str(WORK_DIR / "tampered"),
                         "-r", str(WORK_DIR / "bad.txt")], capture_output=True, text=True)
print("pip exit code:", result.returncode)
print(result.stderr.strip().replace(str(WORK_DIR) + "/", ""))
print("files downloaded:", list((WORK_DIR / "tampered").glob("*")))
```

<pre class="tfs-printed" markdown="0"><code>pip exit code: 1
ERROR: THESE PACKAGES DO NOT MATCH THE HASHES FROM THE REQUIREMENTS FILE. If you have updated the package versions, please update the hashes. Otherwise, examine the package contents carefully; someone may have tampered with them.
    h11==0.16.0 from https://files.pythonhosted.org/packages/04/4b/29cac41a4d98d144bf5f6d33995617b185d14b22401f75ca86f384e87ff1/h11-0.16.0-py3-none-any.whl (from -r bad.txt (line 1)):
        Expected sha256 4e35b956cf45792e4caa5885e69fba00bdbc6ffafbfa020300e549b208ee5ff0
        Expected     or 63cf8bbe7522de3bf65932fda1d9c2772064ffb3dae62d55932da54b31cb6c80
             Got        63cf8bbe7522de3bf65932fda1d9c2772064ffb3dae62d55932da54b31cb6c86
files downloaded: []</code></pre>

pip отказывается наотрез, называет пакет и показывает, какие хеши обещал lock-файл и какой вышел на деле. Скачанное он даже не сохраняет, не говоря уже об установке. Теперь у нас закреплены байты каждого файла, а заодно и номер версии.

Во время установки работает ещё одна программа, которую никто по имени не звал: **бэкенд сборки** (build backend). Чтобы установить perevod из исходников, pip сначала собирает wheel, а поручает это hatchling, бэкенду, названному в `pyproject.toml`. По умолчанию сборка идёт в чистом окружении, с самым новым hatchling, какой нашёлся в этот день.

Hatchling поновее записывает в wheel чуть другие метаданные, и одинаковым байтам конец. Поэтому ему положен собственный lock-файл, а Dockerfile обойдётся без чистого окружения:

```python
write("perevod/build.in", "hatchling\n")
subprocess.run([*COMPILE, "build.in", "-o", "build.lock"], cwd="perevod", check=True)
for line in Path("perevod/build.lock").read_text().splitlines():
    if "==" in line and not line.startswith((" ", "#")):
        print(line.rstrip(" \\"))
```

<pre class="tfs-printed" markdown="0"><code>hatchling==1.32.4
packaging==26.3
pathspec==1.1.1
pluggy==1.7.0
tomlkit==0.15.2
trove-classifiers==2026.9.21.13</code></pre>

## 3. Из чего сделан образ
{: id="3-what-an-image-is"}

Слова «образ Docker» наводят на мысль об образе диска, одном большом файле. На деле это несколько маленьких документов JSON и стопка архивов tar. Лежат они в реестре, и именем каждому служит его собственный хеш sha256. Всё это передаётся по обычному HTTP, и стоит один раз скачать образ вручную, как почти весь остальной урок станет понятен.

Реестров много: Docker Hub, реестр GitHub и другие. Протокол у всех один, OCI distribution spec. Чтобы скачать образ, клиент запрашивает по адресу `/v2/<name>/manifests/<tag>` **манифест**, а потом забирает по адресам `/v2/<name>/blobs/<digest>` всё, что в манифесте перечислено ([OCI distribution spec](https://github.com/opencontainers/distribution-spec/blob/main/spec.md#pulling-manifests)).

Для открытых образов не нужна даже учётная запись, хватит анонимного токена, который живёт недолго. Вся процедура умещается в четыре запроса, и вот функции для них:

```python
INDEX = "application/vnd.oci.image.index.v1+json"
MANIFEST = "application/vnd.oci.image.manifest.v1+json"
DOCKER_LIST = "application/vnd.docker.distribution.manifest.list.v2+json"
DOCKER_MANIFEST = "application/vnd.docker.distribution.manifest.v2+json"


def sha256(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def pull_token(registry, repository):
    scope = f"repository:{repository}:pull"
    if registry == "registry-1.docker.io":
        params = {"service": "registry.docker.io", "scope": scope}
        response = requests.get("https://auth.docker.io/token", params=params)
    else:
        response = requests.get(f"https://{registry}/token", params={"scope": scope})
    return response.json()["token"]


def get_manifest(registry, repository, reference, token):
    accept = ", ".join([INDEX, MANIFEST, DOCKER_LIST, DOCKER_MANIFEST])
    headers = {"Authorization": f"Bearer {token}", "Accept": accept}
    url = f"https://{registry}/v2/{repository}/manifests/{reference}"
    response = requests.get(url, headers=headers)
    response.raise_for_status()
    return response


def get_blob(registry, repository, digest, token):
    headers = {"Authorization": f"Bearer {token}"}
    url = f"https://{registry}/v2/{repository}/blobs/{digest}"
    response = requests.get(url, headers=headers)
    response.raise_for_status()
    assert sha256(response.content) == digest  # the name of a blob is the hash of its bytes
    return response.content
```

В основе образа perevod лежит `python:3.12-slim`, официальный образ Python на Debian. Спросим о нём у Docker Hub:

```python
HUB = "registry-1.docker.io"
hub_token = pull_token(HUB, "library/python")
response = get_manifest(HUB, "library/python", "3.12-slim", hub_token)
print("Content-Type:         ", response.headers["Content-Type"])
print("Docker-Content-Digest:", response.headers["Docker-Content-Digest"])
print("sha256 of the body:   ", sha256(response.content))

index = response.json()
rows = []
attestations = 0
for entry in index["manifests"]:
    platform = entry["platform"]
    if platform["architecture"] == "unknown":
        attestations += 1
        continue
    name = platform["os"] + "/" + platform["architecture"]
    if "variant" in platform:
        name += "/" + platform["variant"]
    rows.append({"platform": name, "manifest": entry["digest"][:19] + "…",
                 "bytes": entry["size"]})
display(table(pd.DataFrame(rows)))
print("and", attestations, "attestation manifests, one per image")
```

<pre class="tfs-printed" markdown="0"><code>Content-Type:          application/vnd.oci.image.index.v1+json
Docker-Content-Digest: sha256:aa943ce411423c7582288f18707ff66eddcbaeb510502d747a72aeb34f30d159
sha256 of the body:    sha256:aa943ce411423c7582288f18707ff66eddcbaeb510502d747a72aeb34f30d159</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">platform</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">manifest</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">bytes</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">linux/amd64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:1148dbb01461…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,746</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">linux/arm/v5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:e353f56390bc…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,748</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">linux/arm/v7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:e3f11fed4d77…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,748</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">linux/arm64/v8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:b224e2fe306f…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,748</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">linux/386</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:0f83099f3138…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,745</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">linux/ppc64le</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:20d5360eb0a6…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,748</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">linux/riscv64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:2628eda9aec1…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,748</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">linux/s390x</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:c806450897d2…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,746</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>and 8 attestation manifests, one per image</code></pre>

Дайджест (digest), который сообщает реестр, — это sha256 отправленных байтов. Спецификация образов OCI делает его ещё и именем: по дайджесту содержимое опознают, по нему же и находят ([OCI image spec: descriptors](https://github.com/opencontainers/image-spec/blob/main/descriptor.md)). Измените один байт, и получится другой объект с другим именем.

Вернулся **индекс образов** (image index). В нём по образу на каждую архитектуру процессора, от x86-64 до мейнфреймов IBM, и столько же аттестаций, то есть записей о том, как каждый образ собирали. `docker pull` выбирает из индекса строку для вашей машины. Спустимся по строке для x86-64 до **конфигурации** (config) и **слоёв** (layers):

```python
for entry in index["manifests"]:
    if entry["platform"]["architecture"] == "amd64":
        amd64 = entry
manifest = get_manifest(HUB, "library/python", amd64["digest"], hub_token).json()
config_digest = manifest["config"]["digest"]
config = json.loads(get_blob(HUB, "library/python", config_digest, hub_token))
print("built:", config["created"])
for item in config["config"]["Env"]:
    if item.startswith("PYTHON_VERSION"):
        print(item)

steps = []
for step in config["history"]:
    if not step.get("empty_layer"):
        steps.append(step["created_by"])
rows = []
for layer, step in zip(manifest["layers"], steps, strict=True):
    command = " ".join(step.split())
    rows.append({"layer": layer["digest"][:19] + "…", "MB": layer["size"] / 1e6,
                 "made by": command[:58]})
display(table(pd.DataFrame(rows), digits=1))
```

<pre class="tfs-printed" markdown="0"><code>built: 2026-10-28T02:03:39.583192962Z
PYTHON_VERSION=3.12.16</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">layer</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">MB</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">made by</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:6fc242d221a6…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">29.9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"># debian.sh --arch &#x27;amd64&#x27; out/ &#x27;trixie&#x27; &#x27;@1793059200&#x27;</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:3eb771151506…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">RUN /bin/sh -c set -eux; apt-get update; apt-get install -</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:f574edac59d9…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">RUN /bin/sh -c set -eux; savedAptMark=&quot;$(apt-mark showmanu</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">sha256:acca7542dfc7…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">RUN /bin/sh -c set -eux; for src in idle3 pip3 pydoc3 pyth</td></tr></tbody></table></div>

Глубже спускаться некуда, это и есть весь образ:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/09/ru/anatomy-light.png" width="760" alt="Тег ведёт к индексу, индекс к манифестам, а манифест к конфигурации и слоям. В индексе по одному манифесту на платформу. В конфигурации записаны окружение, пользователь, команда и хеш каждого распакованного слоя. Слой хранится в виде архива tar с файлами, которые изменил один шаг Dockerfile. Каждый уровень называет следующий по его sha256, поэтому дайджест наверху закрепляет все байты под ним" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/09/ru/anatomy-dark.png" width="760" alt="Тег ведёт к индексу, индекс к манифестам, а манифест к конфигурации и слоям. В индексе по одному манифесту на платформу. В конфигурации записаны окружение, пользователь, команда и хеш каждого распакованного слоя. Слой хранится в виде архива tar с файлами, которые изменил один шаг Dockerfile. Каждый уровень называет следующий по его sha256, поэтому дайджест наверху закрепляет все байты под ним" loading="lazy">

**Слой** — это сжатый gzip архив tar с файлами, которые добавил или изменил один шаг Dockerfile. В **конфигурации**, документе JSON, записано всё, что нужно Docker для запуска: переменные окружения, пользователь, команда и хеш каждого распакованного слоя.

**Манифест** перечисляет дайджесты конфигурации и слоёв, а **индекс** — дайджесты манифестов. Каждый уровень называет следующий по его хешу, поэтому дайджест на самом верху закрепляет все байты под ним. Строка `FROM python:3.12-slim@sha256:…` держит весь базовый образ до последнего файла.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Ловушка</p>

`FROM python:3.12-slim` не закрепляет ничего. Тег только указывает на образ, и Docker говорит об этом без обиняков: «Теги образов изменяемы: издатель может перевесить тег на новый образ» ([Docker: build best practices](https://docs.docker.com/build/building/best-practices/#pin-base-image-versions)).
</div>

Официальные образы пересобирают всякий раз, когда в Debian или Python что-нибудь исправят. Те, кто за них отвечает, «стараются выпускать обновлённые образы для Debian не реже раза в месяц»<sup class="cite">[<a href="#ref-5" id="cite-6" data-ref="5" aria-label="Источник 5: docker-library FAQ and Docker&#x27;s build best practices, on tags and digests.">5</a>]</sup>. Сравним сегодняшний тег с дайджестом, который закреплён в Dockerfile perevod. В день, когда этот Dockerfile писали, тег указывал на этот самый дайджест:

```python
PINNED = "sha256:12316debbfb86890f6b2d825820612741ba527ad5a44e3902759141d572bfe8f"
today = response.headers["Docker-Content-Digest"]
if today == PINNED:
    print("python:3.12-slim still points to the image perevod pins")
else:
    print("python:3.12-slim has moved: today it points to", today[:19] + "…")
pinned = get_manifest(HUB, "library/python", PINNED, hub_token)
print("the pinned image is still served by its digest:", sha256(pinned.content) == PINNED)
```

<pre class="tfs-printed" markdown="0"><code>python:3.12-slim has moved: today it points to sha256:aa943ce41142…
the pinned image is still served by its digest: True</code></pre>

## 4. Почему один Dockerfile даёт два разных образа
{: id="4-why-two-builds-of-one-dockerfile-differ"}

Проект reproducible-builds понимает воспроизводимость строго: «Сборка воспроизводима, если из тех же исходников, в той же среде и по тем же инструкциям любой желающий получит точные, бит в бит, копии всех указанных артефактов»<sup class="cite">[<a href="#ref-6" id="cite-7" data-ref="6" aria-label="Источник 6: reproducible-builds.org: the definition, and SOURCEDATEEPOCH.">6</a>]</sup>.

Для образа «бит в бит» означает одинаковый дайджест на самом верху. Хлопотать об этом стоит ради одного: тогда всякий может проверить, что образ собран из тех исходников, которые ему показали. Достаточно собрать его самому и сравнить один хеш.

Сам Docker ничего подобного не обещает. Соберите один Dockerfile дважды без кэша, и дайджестов получится два.

Так вышло и с первыми двумя сборками образа для этого урока, причём различия засели в местах, к самой программе отношения не имеющих. Два из них можно воспроизвести прямо здесь.

Начнём со времени. Слой хранится в виде архива tar, а tar записывает, когда изменился каждый файл. Упакуем исходники perevod как слой, потом «сохраним» те же файлы минутой позже и упакуем снова. Так вышло бы и в CI, на сервере автоматической сборки, где репозиторий каждый раз скачивают заново:

```python
commit_time = subprocess.run(["git", "log", "-1", "--format=%ct"], capture_output=True,
                             text=True, check=True)
EPOCH = int(commit_time.stdout)  # the time of the commit the notebook started from


def layer_digest(folder, normalize):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for path in sorted(Path(folder).rglob("*")):
            info = tar.gettarinfo(str(path), arcname=str(path.relative_to(folder)))
            if normalize:
                info.mtime = min(info.mtime, EPOCH)  # no time later than the commit
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
            if path.is_file():
                with open(path, "rb") as file:
                    tar.addfile(info, file)
            else:
                tar.addfile(info)
    return sha256(gzip.compress(buffer.getvalue(), mtime=0))  # gzip stores a time too


def touch(path):
    stat = path.stat()
    os.utime(path, (stat.st_atime, stat.st_mtime + 60))


SOURCE = Path("perevod/src")
as_is = layer_digest(SOURCE, normalize=False)
normalized = layer_digest(SOURCE, normalize=True)
for path in SOURCE.rglob("*.py"):
    touch(path)
print("as on disk:", as_is[:23], "->", layer_digest(SOURCE, normalize=False)[:23])
print("normalized:", normalized[:23], "->", layer_digest(SOURCE, normalize=True)[:23])
```

<pre class="tfs-printed" markdown="0"><code>as on disk: sha256:9e9b126813cbaec2 -&gt; sha256:e673f23034cdb19a
normalized: sha256:c25edb033761b87c -&gt; sha256:c25edb033761b87c</code></pre>

Файлы те же до последнего байта, а дайджест новый. Лекарство простое: всё, что новее коммита, пометить временем коммита, а имя владельца выбросить.

BuildKit, движок `docker build`, умеет ровно это, если его попросить. Время он берёт из переменной `SOURCE_DATE_EPOCH`, о которой условились в проекте reproducible-builds, а с параметром вывода `rewrite-timestamp=true` следит, чтобы ни один файл ни в одном слое не оказался новее <sup class="cite">[<a href="#ref-7" id="cite-8" data-ref="7" aria-label="Источник 7: BuildKit: reproducible builds; Docker: image exporter options.">7</a>]</sup>.

Вторая причина прячется внутри самих файлов. Каждый установленный `.py` pip компилирует в байт-код, файл `.pyc`, а `.pyc` начинается с заголовка в 16 байт, по которому Python узнаёт, не устарел ли этот кэш. По умолчанию в заголовке стоит время, когда изменился исходник:

```python
module = Path("perevod/src/perevod/config.py")
target = WORK_DIR / "config.pyc"


def compiled():
    py_compile.compile(str(module), cfile=str(target))
    return target.read_bytes()


def header(pyc):
    flags = int.from_bytes(pyc[4:8], "little")
    if flags == 0:
        mtime = int.from_bytes(pyc[8:12], "little")
        size = int.from_bytes(pyc[12:16], "little")
        return f"flags {flags}, source modified at {mtime}, source size {size}"
    return f"flags {flags}, source hash {pyc[8:16].hex()}"


first = compiled()
touch(module)
second = compiled()
print(header(first))
print(header(second))
print("same bytes:", first == second)
```

<pre class="tfs-printed" markdown="0"><code>flags 0, source modified at 1793220667, source size 1856
flags 0, source modified at 1793220727, source size 1856
same bytes: False</code></pre>

Время в архиве можно подровнять, но время внутри файла эту стрижку переживёт, а файлов `.pyc` pip ставит тысячи. PEP 552 добавил второй вид заголовка, с хешем исходника вместо времени, и `py_compile`, к которому pip обращается через `compileall`, сам переходит на него, когда задана `SOURCE_DATE_EPOCH` <sup class="cite">[<a href="#ref-8" id="cite-9" data-ref="8" aria-label="Источник 8: PEP 552: Deterministic pycs; pycompile.">8</a>]</sup>:

```python
os.environ["SOURCE_DATE_EPOCH"] = str(EPOCH)
first = compiled()
touch(module)
second = compiled()
del os.environ["SOURCE_DATE_EPOCH"]
print(header(first))
print(header(second))
print("same bytes:", first == second)
```

<pre class="tfs-printed" markdown="0"><code>flags 3, source hash 6e4327a19146f24e
flags 3, source hash 6e4327a19146f24e
same bytes: True</code></pre>

Флаги 3 означают «хеш с проверкой»: импортируя модуль, Python сравнивает записанный хеш с хешем исходника. Байтам теперь безразлично, когда сохранили файл.

С Dockerfile, однако, есть тонкость. BuildKit передаёт `SOURCE_DATE_EPOCH` в сборку, но шагу `RUN` видны только те аргументы, которые объявлены в Dockerfile строкой `ARG`. Забудьте эту единственную строку, и pip внутри образа о переменной не узнает.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/09/ru/pyc-light.png" width="760" alt="Два .pyc из одного исходника, сохранённого с разницей в минуту: по умолчанию разные, а с SOURCE_DATE_EPOCH одинаковые. В обычном заголовке из 16 байт стоят сигнатура, флаги 0, время и размер исходника; время разное, и файлы различаются. Если задана SOURCE_DATE_EPOCH, после сигнатуры и флагов 3 идёт хеш исходника длиной 8 байт, и файлы совпадают" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/09/ru/pyc-dark.png" width="760" alt="Два .pyc из одного исходника, сохранённого с разницей в минуту: по умолчанию разные, а с SOURCE_DATE_EPOCH одинаковые. В обычном заголовке из 16 байт стоят сигнатура, флаги 0, время и размер исходника; время разное, и файлы различаются. Если задана SOURCE_DATE_EPOCH, после сигнатуры и флагов 3 идёт хеш исходника длиной 8 байт, и файлы совпадают" loading="lazy">

Этими двумя причинами дело не кончилось. Вот весь список, от первых наивных сборок до двух одинаковых:

| Что различалось | Почему | Как исправили |
|---|---|---|
| время файлов в каждом слое | у файла то время, когда его записали | `SOURCE_DATE_EPOCH` и `rewrite-timestamp=true` |
| даты в конфигурации образа | взяты с часов в момент сборки | `SOURCE_DATE_EPOCH` |
| каждый `.pyc`, записанный pip | в заголовке стоит время исходника | `ARG SOURCE_DATE_EPOCH`, чтобы её увидел pip |
| файл журнала в слое с моделью | hf-xet ставит в имя журнала время | удалить его в том же `RUN` |
| базовый образ через месяц | тег переехал | `FROM python:3.12-slim@sha256:…` |
| пакеты через месяц | вышли новые версии | lock-файл с хешами |
| метаданные wheel | pip скачивает самый новый hatchling | `build.lock` и `--no-build-isolation` |
| архивы и разбор Dockerfile | каждая версия BuildKit пишет и разбирает по-своему | версия BuildKit закреплена в CI |
| аттестации | в них записано, когда и где шла сборка | `--provenance=false --sbom=false` |

Порядок записей в архиве tar, вообще говоря, тоже может гулять, но у BuildKit он от сборки к сборке совпал. А одну причину таблица проглядела. С нею вышел perevod 0.3.0, и до неё мы доберёмся в разделе 7.

## 5. Пишем Dockerfile для perevod
{: id="5-perevods-dockerfile"}

Прежде чем браться за образ, внесём в пакет две небольшие правки. Образ работает где-то там, куда вам не заглянуть, поэтому он должен уметь представиться. Пусть `/health` сообщает вместе с версией пакета и коммит модели. А переводчик пусть запоминает, откуда взялись его веса, благо снимок, скачанный с Hub, лежит в папке, названной по коммиту:

```python
TRANSLATOR = "perevod/src/perevod/translator.py"
replace(TRANSLATOR, "        self.generation = generation\n",
        "        self.generation = generation\n"
        "        self.source = None  "
        "# where the weights came from; from_pretrained fills it in\n")
replace(TRANSLATOR,
        "        if not path.is_dir():\n"
        "            path = Path(snapshot_download(model, revision=revision, "
        "allow_patterns=FILES))\n",
        "        if path.is_dir():\n"
        "            source = str(path)\n"
        "        else:\n"
        "            path = Path(snapshot_download(model, revision=revision, "
        "allow_patterns=FILES))\n"
        '            source = f"{model}@{path.name}"  '
        "# a snapshot's folder is named by its commit\n")
replace(TRANSLATOR,
        "        return cls(network.to(device), tokenizer, "
        "GenerationConfig.from_dict(settings))\n",
        "        generation = GenerationConfig.from_dict(settings)\n"
        "        translator = cls(network.to(device), tokenizer, generation)\n"
        "        translator.source = source\n"
        "        return translator\n")
```

Сервер эти сведения отдаёт, а его тест проверяет, верны ли они:

```python
replace("perevod/src/perevod/server.py",
        "    async def health():\n"
        '        return {"status": "ok", "version": __version__}\n',
        "    async def health():  "
        "# what is running: the package's version and the model's commit\n"
        "        model = app.state.batcher.translator.source\n"
        '        return {"status": "ok", "version": __version__, "model": model}\n')
replace("perevod/tests/test_server.py",
        "def test_the_health_check(client):\n"
        '    assert client.get("/health").json()["status"] == "ok"\n',
        "def test_the_health_check_names_the_model(client, tiny_dir):\n"
        '    health = client.get("/health").json()\n'
        '    assert health["status"] == "ok"\n'
        '    assert health["model"] == str(tiny_dir)\n')
replace("perevod/src/perevod/__init__.py", '__version__ = "0.2.0"', '__version__ = "0.3.1"')
```

Сам Dockerfile стоит в конце этого разбора. Пройдём его сверху вниз.

`FROM` берёт образ Python по дайджесту, как в разделе 3. Разбирает Dockerfile сам BuildKit, поэтому, закрепив в CI его версию, мы закрепили и разборщик. (Строка `# syntax=` на самом верху может назвать разборщик поновее, который сам лежит в реестре образом. Тогда закрепляйте дайджестом и его.)

`ARG SOURCE_DATE_EPOCH` — та самая строка из раздела 4, благодаря которой pip видит время сборки. Дальше вместо root заводится пользователь с uid 1000: у процесса, которому незачем писать в систему, не должно быть и такой возможности.

Зависимости ставятся раньше кода и в точности такими, как записаны. Параметр `--require-hashes` включает проверку, а `--no-deps` велит pip ставить только перечисленное в lock-файле, где и так перечислено всё. Порядок важен и для скорости.

Docker кэширует каждый шаг и повторяет его, лишь когда изменилось то, от чего он зависит. Поэтому медленный шаг с установкой PyTorch, который меняется реже всех, стоит первым, и после правки в коде perevod пересобираются одни дешёвые шаги за ним.

Сам пакет ставится с `--no-build-isolation`, чтобы pip собрал его тем hatchling из lock-файла, который установлен шагом раньше. Затем в отдельную папку ложится модель, взятая на том коммите, который закреплён в perevod.

Кроме модели, от загрузки остаётся кое-какой мусор в `~/.cache`, и выметают его в том же шаге. Отложить уборку нельзя: файл, стёртый шагом позже, навсегда остаётся в предыдущем слое.

Наконец, `HF_HUB_OFFLINE=1`. С этой переменной работающий контейнер «не отправит ни одного HTTP-запроса к Hugging Face Hub» ([huggingface_hub: environment variables](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables#hfhuboffline)), так что образу не нужна сеть, и тайком он ничего не докачает. Метки рассказывают, откуда образ взялся, и по одной из них, `org.opencontainers.image.source`, GitHub связывает его с репозиторием.

```python
write("perevod/Dockerfile", """
# perevod's server with its model inside: one commit builds one image, bit for bit.
# The base image by digest; the Dockerfile's parser comes with BuildKit, pinned in CI.
FROM \\
    python:3.12-slim@sha256:12316debbfb86890f6b2d825820612741ba527ad5a44e3902759141d572bfe8f

# a fixed time instead of the clock: with it pip writes .pyc files that don't record when
ARG SOURCE_DATE_EPOCH
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1
RUN useradd --uid 1000 --create-home perevod
WORKDIR /home/perevod

# dependencies first, exactly as locked: they change least often, so this layer is cached
COPY requirements.lock build.lock ./
RUN pip install --require-hashes --no-deps -r requirements.lock -r build.lock \\
        --extra-index-url https://download.pytorch.org/whl/cpu

# the package itself, built with the locked build backend
COPY pyproject.toml README.md ./src/
COPY src ./src/src
RUN pip install --no-deps --no-build-isolation ./src && rm -rf ./src

# the model, at the commit this version of perevod was tested with, in a folder of its own;
# the rest of what the download leaves in ~/.cache goes: hf-xet's log is named by the time,
# and huggingface_hub caches a list of AI agents that the Hub can change at any moment
ENV HF_HUB_CACHE=/home/perevod/models
USER perevod
RUN python -c "from perevod import Translator; Translator.from_pretrained()" \\
    && rm -rf /home/perevod/.cache
ENV HF_HUB_OFFLINE=1

ARG VERSION=dev REVISION=unknown
LABEL org.opencontainers.image.source=https://github.com/mlsamurai/transformers-from-scratch \\
      org.opencontainers.image.version=$VERSION \\
      org.opencontainers.image.revision=$REVISION
EXPOSE 8000
CMD ["perevod-server", "--host", "0.0.0.0", "--port", "8000"]
""")
assert PINNED in Path("perevod/Dockerfile").read_text()
```

Контекстом сборки, то есть папкой, которую Docker отправляет в BuildKit, у нас служит `perevod/`. На входе стоит `.dockerignore`. Он не пропускает ни того, что образу не нужно, ни того, что изменило бы его байты, не меняя программы, вроде кэшей Python:

```python
write("perevod/.dockerignore", """
# only what the image needs: the code, its metadata and the lock files
tests
**/__pycache__
.pytest_cache
.ruff_cache
dist
build
*.egg-info
""")
```

Если Docker у вас есть, образ соберут и запустят вот эти команды. Параметры те же, что и в CI ниже (BuildKit входит в Docker Desktop и OrbStack):

```bash
cd perevod
export SOURCE_DATE_EPOCH=$(git log -1 --format=%ct)
docker buildx build . --build-arg SOURCE_DATE_EPOCH --provenance=false --sbom=false \
    --output type=docker,name=perevod:dev,rewrite-timestamp=true
docker run --rm -p 8000:8000 perevod:dev
```

А так образ переводит вовсе без сети, командной строкой из седьмого урока:

```bash
docker run --rm --network none perevod:dev perevod "Tom is afraid of the dark."
```

Если вы ограничиваете контейнеру процессоры, берегитесь. `docker run --cpus 2` задаёт квоту на процессорное время, а процессоры контейнер видит по-прежнему все. PyTorch квот не читает: он заводит столько потоков, сколько у машины физических ядер, и вся эта толпа дерётся за время двух процессоров. Назовите ему число потоков прямо, параметром `-e OMP_NUM_THREADS=2`.

## 6. Дважды собери, один раз опубликуй
{: id="6-build-twice-publish-once"}

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Воспроизводимость, за которой никто не следит, тихо портится. Однажды какой-нибудь шаг сборки начнёт записывать в образ текущее время, и выяснится это, разумеется, в тот самый день, когда одинаковые байты понадобятся позарез. Поэтому задание CI, которое публикует образ, его же и проверяет.
</div>

На каждый пулл-реквест, который задевает пакет, задание собирает образ дважды, второй раз совсем без кэша, и сравнивает два дайджеста. На тег выпуска оно делает то же самое, а потом отправляет первую сборку в GitHub Container Registry, `ghcr.io`, под именем `ghcr.io/xmarva/perevod:<version>`.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/09/ru/ci-light.png" width="760" alt="Образ собирают дважды и публикуют, только если дайджесты совпали. Задание в GitHub Actions запускается от пулл-реквеста или от тега выпуска. Оно собирает образ для x86-64 и ARM, потом собирает его ещё раз с нуля и сравнивает два дайджеста; если они различаются, задание падает. На тег выпуска первая сборка отправляется в ghcr.io/xmarva/perevod, а тегом ей служит версия пакета" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/09/ru/ci-dark.png" width="760" alt="Образ собирают дважды и публикуют, только если дайджесты совпали. Задание в GitHub Actions запускается от пулл-реквеста или от тега выпуска. Оно собирает образ для x86-64 и ARM, потом собирает его ещё раз с нуля и сравнивает два дайджеста; если они различаются, задание падает. На тег выпуска первая сборка отправляется в ghcr.io/xmarva/perevod, а тегом ей служит версия пакета" loading="lazy">

Весь рабочий процесс приведён ниже, но кое-что в нём стоит пояснить заранее. `SOURCE_DATE_EPOCH` равна времени коммита, поэтому и через год тот же коммит соберётся с тем же временем.

Эмулятор QEMU позволяет машине x86 собрать образ и для ARM, чтобы не обидеть тех, у кого Apple silicon или сервер на ARM. Сборщик закреплён, `moby/buildkit:v0.34.1`, потому что другая версия BuildKit может упаковать те же файлы в другие байты.

Аттестации выключены: в них записано, когда и где шла сборка, поэтому двух одинаковых не бывает. В реестр задание входит с токеном, который GitHub выдаёт каждому запуску, а в правах задания для этого записано `packages: write` <sup class="cite">[<a href="#ref-9" id="cite-10" data-ref="9" aria-label="Источник 9: GitHub: publishing Docker images and the Container registry.">9</a>]</sup>.

```python
write(".github/workflows/image.yml", """
name: image

# perevod's Docker image. On pull requests that touch the package: build it twice and check
# that the two builds are the same, bit for bit. On a release tag: the same, and publish it.
on:
  push:
    tags: ["perevod-v*"]
  pull_request:
    paths: ["perevod/**", ".github/workflows/image.yml"]

env:
  IMAGE: ghcr.io/xmarva/perevod
  PLATFORMS: linux/amd64,linux/arm64
  # OCI media types in both builds, and no attestations: those record when and where a build
  # ran, so no two builds have the same ones
  OUTPUT: oci-mediatypes=true,rewrite-timestamp=true
  PUSH: ${{ github.ref_type == 'tag' }}  # only a release tag publishes

jobs:
  image:
    runs-on: ubuntu-latest
    permissions:
      contents: read
      packages: write
    steps:
      - uses: actions/checkout@v7
      - uses: docker/setup-qemu-action@v4  # runs the arm64 build on an x86 machine
      - uses: docker/setup-buildx-action@v4
        with:
          driver-opts: image=moby/buildkit:v0.34.1  # a pinned builder writes the same bytes
      - name: Settings from the commit
        run: |
          echo "SOURCE_DATE_EPOCH=$(git log -1 --format=%ct)" >> "$GITHUB_ENV"
          init=perevod/src/perevod/__init__.py
          version=$(sed -n 's/^__version__ = "\\(.*\\)"$/\\1/p' "$init")
          echo "VERSION=$version" >> "$GITHUB_ENV"
          echo "REVISION=$GITHUB_SHA" >> "$GITHUB_ENV"
      - name: The tag matches the package's version
        if: github.ref_type == 'tag'
        run: test "$GITHUB_REF_NAME" = "perevod-v$VERSION"
      - uses: docker/login-action@v4
        if: github.ref_type == 'tag'
        with:
          registry: ghcr.io
          username: ${{ github.actor }}
          password: ${{ secrets.GITHUB_TOKEN }}
      - name: Build, and push on a release tag
        run: |
          docker buildx build perevod --platform "$PLATFORMS" \\
            --provenance=false --sbom=false \\
            --build-arg SOURCE_DATE_EPOCH --build-arg VERSION --build-arg REVISION \\
            --output "type=image,name=$IMAGE:$VERSION,push=$PUSH,$OUTPUT" \\
            --metadata-file first.json
      - name: Build again from scratch, and compare
        run: |
          docker buildx build perevod --platform "$PLATFORMS" \\
            --provenance=false --sbom=false --no-cache \\
            --build-arg SOURCE_DATE_EPOCH --build-arg VERSION --build-arg REVISION \\
            --output "type=oci,dest=second.tar,$OUTPUT" --metadata-file second.json
          first=$(jq -r '."containerimage.digest"' first.json)
          second=$(jq -r '."containerimage.digest"' second.json)
          echo "first build:  $first"
          echo "second build: $second"
          test "$first" = "$second"
""")
```

В README допишем команды, которые запускают образ, а заодно и сервер, о котором README версии 0.2.0 так и не обмолвился:

````python
replace("perevod/README.md", 'perevod "I think, therefore I am."',
        'perevod "Tom is afraid of the dark."')
replace("perevod/README.md", "The model was trained on short everyday sentences", """\
As a service, with an HTTP API at `/translate`, its documentation at `/docs`, and with
`--demo` a page at `/`:

```bash
pip install "perevod[demo] @ git+$REPO#subdirectory=perevod"
perevod-server --port 8000 --demo
```

Or from the image of a release, with the model inside, which needs no network to run:

```bash
docker run --rm -p 8000:8000 ghcr.io/xmarva/perevod:0.3.1
curl -X POST localhost:8000/translate -H "Content-Type: application/json" \\
    -d '{"text": "Hello!"}'
```

The model was trained on short everyday sentences""")
````

Рабочий процесс запускается по тегу выпуска ([его запуски](https://github.com/mlsamurai/transformers-from-scratch/actions/workflows/image.yml)), и кончиться он может двояко: либо в журнале стоят два равных дайджеста, либо задание падает. Опубликованный образ открыт для всех, поэтому ноутбук сам проверит, что получилось. Реестр на этот раз принадлежит GitHub, а запросы те же четыре:

```python
VERSION = "0.3.1"
GHCR = "ghcr.io"
IMAGE = "xmarva/perevod"
ghcr_token = pull_token(GHCR, IMAGE)
response = get_manifest(GHCR, IMAGE, VERSION, ghcr_token)
print(f"{GHCR}/{IMAGE}:{VERSION}", response.headers["Docker-Content-Digest"])

manifests = {}
configs = {}
for entry in response.json()["manifests"]:
    arch = entry["platform"]["architecture"]
    manifests[arch] = get_manifest(GHCR, IMAGE, entry["digest"], ghcr_token).json()
    config_digest = manifests[arch]["config"]["digest"]
    configs[arch] = json.loads(get_blob(GHCR, IMAGE, config_digest, ghcr_token))
for name, value in configs["amd64"]["config"]["Labels"].items():
    print(name, "=", value)
```

<pre class="tfs-printed" markdown="0"><code>ghcr.io/xmarva/perevod:0.3.1 sha256:8b46a084770cc8cd7aac71ca30ffd1c95807ad79af9200f5e7fb28464b27839b
org.opencontainers.image.revision = 1db63fa5a13dd09d00be9b7c6179850a1894500a
org.opencontainers.image.source = https://github.com/mlsamurai/transformers-from-scratch
org.opencontainers.image.version = 0.3.1</code></pre>

Метки говорят, из какого коммита собран образ. А раз архитектур две, можно ещё и сравнить их слой за слоем:

```python
def short(command):
    command = " ".join(command.split())
    command = command.split(" /bin/sh -c ")[-1].replace(" # buildkit", "")
    return command[:56]


steps = []
for step in configs["amd64"]["history"]:
    if not step.get("empty_layer"):
        steps.append(step["created_by"])
rows = []
for k, step in enumerate(steps):
    x86 = manifests["amd64"]["layers"][k]
    arm = manifests["arm64"]["layers"][k]
    same = "yes" if x86["digest"] == arm["digest"] else "no"
    rows.append({"step": short(step), "MB (x86)": x86["size"] / 1e6, "same on ARM": same})
display(table(pd.DataFrame(rows), digits=1))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">step</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">MB (x86)</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">same on ARM</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;"># debian.sh --arch &#x27;amd64&#x27; out/ &#x27;trixie&#x27; &#x27;@1792531975&#x27;</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">29.8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">set -eux; apt-get update; apt-get install -y --no-instal</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">set -eux; savedAptMark=&quot;$(apt-mark showmanual)&quot;; apt-get</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">12.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">set -eux; for src in idle3 pip3 pydoc3 python3 python3-c</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">useradd --uid 1000 --create-home perevod</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">WORKDIR /home/perevod</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">COPY requirements.lock build.lock ./</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">pip install --require-hashes --no-deps -r requirements.l</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">285.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">COPY pyproject.toml README.md ./src/</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">COPY src ./src/src</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">pip install --no-deps --no-build-isolation ./src &amp;&amp; rm -</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">no</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">python -c &quot;from perevod import Translator; Translator.fr</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">35.9</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">yes</td></tr></tbody></table></div>

Большинство слоёв различается, как и должно быть: Debian, Python и PyTorch для каждого процессора компилируют отдельно. Интереснее остальные строки. Скопированные файлы на обеих архитектурах одинаковы до байта, и слой с моделью тоже, хотя делали его дважды: на каждой архитектуре (для ARM внутри эмулятора) запускали Python и сохраняли всё, что записала загрузка.

Два разных процессора, один из них и вовсе эмулированный, выдали одни и те же байты, потому что ничто в этом слое не зависит от того, когда и где его сделали.

А два наших маленьких слоя не сошлись, и до причины пришлось докапываться. Оба хранят время, доставшееся им в наследство от базового образа, а его для каждой архитектуры собирали отдельно, с разницей в несколько минут.

Команда `useradd` копирует новому пользователю стартовые файлы из `/etc/skel` вместе с их прежним временем. А pip, стоит его запустить, заставляет Python импортировать несколько модулей стандартной библиотеки, для которых в базовом образе кэша ещё не было. Их `.pyc` Python записывает в тот слой, где устанавливается perevod.

При импорте Python всегда пишет заголовки со временем, что бы ни стояло в `SOURCE_DATE_EPOCH`: переменная меняет лишь значение по умолчанию у `py_compile` и `compileall`. А время берётся от файлов стандартной библиотеки, то есть опять из базового образа.

Параметр `rewrite-timestamp` тут не помощник: он переписывает только то время, которое позже `SOURCE_DATE_EPOCH`, а наше более раннее. Впрочем, внутри одной архитектуры оно закреплено вместе с базовым образом, поэтому две сборки всё равно совпадают.

Проверка в CI, надо признать, щадящая: образ собирают дважды на одной машине с разницей в несколько минут. Воспроизводимая сборка замахивается на большее. Те же байты должен получить кто угодно, где угодно и спустя сколько угодно времени.

Через день после выпуска тот же коммит пересобрали на макбуке с процессором ARM, той же командой и тем же закреплённым BuildKit. Свежий сборщик выдал в точности опубликованный дайджест.

Зато сборщик, который уже собирал прежние версии, подвёл: у одной папки в одном слое осталось время старой сборки, и дайджест вышел другой. Так что пересобирайте на свежем сборщике, как всегда и делает CI.

## 7. Запускаем образ без Docker
{: id="7-the-image-without-docker"}

Запустить Docker ноутбук не может, зато может проделать всё, что делает Docker, когда скачивает образ: загрузить слои, сверить каждый с его дайджестом и распаковать один поверх другого в общую папку. Она и станет файловой системой образа.

При распаковке легко забыть одну мелочь. Слой не может изменить тот, что лежит под ним, поэтому, когда шаг удаляет файл, в его слое остаётся пустая метка с именем `.wh.<name>`. Называют её **whiteout**, по-русски «замазка». Встретив такую, нужно убрать помеченный файл из того, что уже распаковано.

К тому же архив tar из интернета заслуживает подозрения. Фильтр `data` в Python отвергает всё, что легло бы за пределами папки, в том числе ссылки на абсолютные пути: они указывали бы мимо образа, в систему этой самой машины <sup class="cite">[<a href="#ref-10" id="cite-11" data-ref="10" aria-label="Источник 10: Python: tarfile extraction filters; the dynamic loader: ld.so(8).">10</a>]</sup>.

```python
MACHINES = {"x86_64": ("amd64", "x86_64-linux-gnu", "ld-linux-x86-64.so.2"),
            "aarch64": ("arm64", "aarch64-linux-gnu", "ld-linux-aarch64.so.1")}
ARCH, TRIPLET, LOADER = MACHINES[os.uname().machine]
ROOT = WORK_DIR / "rootfs"
shutil.rmtree(ROOT, ignore_errors=True)
ROOT.mkdir()
refused = []


def unpack(member, path):
    name = Path(member.name)
    if name.name.startswith(".wh."):  # a whiteout: a later layer deleted this file
        gone = Path(path) / name.parent / name.name.removeprefix(".wh.")
        if gone.is_dir() and not gone.is_symlink():
            shutil.rmtree(gone)
        elif gone.exists() or gone.is_symlink():
            gone.unlink()
        return None
    try:
        return tarfile.data_filter(member, path)
    except tarfile.FilterError:
        refused.append(member.name)
        return None


start = time.time()
downloaded = 0
for layer in manifests[ARCH]["layers"]:
    data = get_blob(GHCR, IMAGE, layer["digest"], ghcr_token)  # checked against its digest
    downloaded += len(data)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        tar.extractall(ROOT, filter=unpack)
seconds = time.time() - start
print(f"{downloaded / 1e6:.0f} MB downloaded, checked and unpacked in {seconds:.0f} s")
print(len(refused), "links refused, for example", refused[:3])
```

<pre class="tfs-printed" markdown="0"><code>365 MB downloaded, checked and unpacked in 37 s
185 links refused, for example [&#x27;etc/alternatives/awk&#x27;, &#x27;etc/alternatives/awk.1.gz&#x27;, &#x27;etc/alternatives/builtins.7.gz&#x27;]</code></pre>

Отказ получили ссылки Debian вроде `/etc/alternatives/awk`, ведущие на абсолютные пути. Смысл в них есть только внутри контейнера, и нашей программе они не нужны. Осмотримся:

```python
print(sorted(path.name for path in ROOT.iterdir()))
site = ROOT / "usr/local/lib/python3.12/site-packages"
print(len(list(site.glob("*.dist-info"))), "installed packages")
models = ROOT / "home/perevod/models"
for path in sorted(models.rglob("*")):
    if path.is_file() and "snapshots" in path.parts:
        print(path.relative_to(models), f"{path.stat().st_size:,} bytes")
leftovers = []
if (ROOT / "home/perevod/.cache").exists():
    leftovers = list((ROOT / "home/perevod/.cache").rglob("*"))
print("anything in ~/.cache:", leftovers or "no")
```

<pre class="tfs-printed" markdown="0"><code>[&#x27;bin&#x27;, &#x27;boot&#x27;, &#x27;dev&#x27;, &#x27;etc&#x27;, &#x27;home&#x27;, &#x27;lib&#x27;, &#x27;lib64&#x27;, &#x27;media&#x27;, &#x27;mnt&#x27;, &#x27;opt&#x27;, &#x27;proc&#x27;, &#x27;root&#x27;, &#x27;run&#x27;, &#x27;sbin&#x27;, &#x27;srv&#x27;, &#x27;sys&#x27;, &#x27;tmp&#x27;, &#x27;usr&#x27;, &#x27;var&#x27;]
41 installed packages
models--xmarva--perevod-en-ru/snapshots/4abc0d63e862ca99d2bd99cd1007e4a9fe47c358/config.json 235 bytes
models--xmarva--perevod-en-ru/snapshots/4abc0d63e862ca99d2bd99cd1007e4a9fe47c358/generation_config.json 58 bytes
models--xmarva--perevod-en-ru/snapshots/4abc0d63e862ca99d2bd99cd1007e4a9fe47c358/model.safetensors 38,453,000 bytes
models--xmarva--perevod-en-ru/snapshots/4abc0d63e862ca99d2bd99cd1007e4a9fe47c358/tokenizer.json 1,230,871 bytes
anything in ~/.cache: no</code></pre>

Перед нами целая система Linux, пакеты Python и модель на том коммите, который закреплён в perevod. Та ли это модель, что лежит на Hub? Hub хранит sha256 каждого большого файла, поэтому спросим у него и вычислим хеш файла из образа:

```python
from huggingface_hub import HfApi

MODEL = "xmarva/perevod-en-ru"
REVISION = "4abc0d63e862ca99d2bd99cd1007e4a9fe47c358"
info = HfApi().model_info(MODEL, revision=REVISION, files_metadata=True)
for file in info.siblings:
    if file.rfilename == "model.safetensors":
        hub_sha = file.lfs.sha256
snapshot = models / "models--xmarva--perevod-en-ru" / "snapshots" / REVISION
weights = snapshot / "model.safetensors"
image_sha = hashlib.sha256(weights.read_bytes()).hexdigest()
print("on the Hub:   ", hub_sha)
print("in the image: ", image_sha)
print("the same:", hub_sha == image_sha)
```

<pre class="tfs-printed" markdown="0"><code>on the Hub:    0b085d1e77815f47b17cbd5b400ec735edff9a222fb9e18c32c00101168e021d
in the image:  0b085d1e77815f47b17cbd5b400ec735edff9a222fb9e18c32c00101168e021d
the same: True</code></pre>

Пора вернуться к причине, которую проглядела таблица из раздела 4. perevod 0.3.0 прошёл проверку CI, две сборки совпали, и всё же в слое с моделью остался файл, которому там было нечего делать. Откроем этот слой в образе 0.3.0:

```python
old_index = get_manifest(GHCR, IMAGE, "0.3.0", ghcr_token).json()
for entry in old_index["manifests"]:
    if entry["platform"]["architecture"] == ARCH:
        old_manifest = get_manifest(GHCR, IMAGE, entry["digest"], ghcr_token).json()
old_model_layer = get_blob(GHCR, IMAGE, old_manifest["layers"][-1]["digest"], ghcr_token)
with tarfile.open(fileobj=io.BytesIO(old_model_layer), mode="r:gz") as tar:
    for member in tar.getmembers():
        if member.isfile() and "/hub/" not in member.name:
            print(member.name, member.size, "bytes")
    found = tar.extractfile("home/perevod/.cache/huggingface/.agent_harnesses.json")
    agents = json.loads(found.read())
names = list(agents["harnesses"])
print(len(names), "AI coding agents, starting with", names[:4])
```

<pre class="tfs-printed" markdown="0"><code>home/perevod/.cache/huggingface/.agent_harnesses.json 5778 bytes
25 AI coding agents, starting with [&#x27;antigravity&#x27;, &#x27;augment-cli&#x27;, &#x27;cline&#x27;, &#x27;cowork&#x27;]</code></pre>

Рядом с моделью пристроился список ИИ-агентов для программирования. Библиотека huggingface_hub 2.x помечает свои запросы именем агента, который их сделал, если такой есть. Чтобы узнавать агентов в лицо, она скачивает с Hub их список, «не чаще раза в день», и кэширует его в `~/.cache/huggingface`.

Список живёт на сервере Hub и меняется, когда туда добавляют агента. Две сборки выпуска совпали, но тот же коммит, пересобранный после следующей правки в списке, с ними бы уже не сошёлся: в слое с моделью лежал бы другой файл, и дайджест вышел бы другой.

Файл, который сборка скачивает с сервера, не закрепит никто, кроме неё самой. perevod 0.3.1 держит модель в отдельной папке, а всё остальное в `~/.cache` удаляет в том же шаге. Эту строку вы и видели в Dockerfile.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Любой шаг, который запускает программу, сохраняет всё, что она записала, в том числе и то, о чём вы не просили. Загляните внутрь слоя хотя бы раз.
</div>

Теперь запустим образ. Контейнер — это, в сущности, обычный процесс, которому папка образа видна как вся его файловая система.

Docker добивается этого с помощью пространств имён (namespaces) в ядре Linux, а ноутбуку они недоступны. Но нам хватит и приёма попроще: запустим Python из образа через динамический загрузчик из того же образа. Так называется программа, с которой в Linux начинается запуск любого исполняемого файла и которая подгружает его библиотеки.

Покажите загрузчику библиотеки образа, и он запустит оттуда же Python вместе с библиотекой C и всеми пакетами, что бы ни стояло на самой машине. Окружение возьмём из конфигурации образа, а пути в нём перенесём внутрь нашей папки:

```python
config = configs[ARCH]["config"]
env = {}
for item in config["Env"]:
    name, value = item.split("=", 1)
    if value.startswith("/home/"):
        value = str(ROOT) + value  # a path inside the image
    env[name] = value
env["PATH"] = os.environ["PATH"]
env["HOME"] = str(ROOT / "home/perevod")
env["PYTHONHOME"] = str(ROOT / "usr/local")
env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
libraries = [ROOT / "usr/local/lib", ROOT / "usr/lib" / TRIPLET]
PYTHON = [str(ROOT / "usr/lib" / TRIPLET / LOADER), "--library-path",
          ":".join(str(path) for path in libraries), str(ROOT / "usr/local/bin/python3.12")]
for name in ["HF_HUB_OFFLINE", "HF_HUB_CACHE", "PYTHON_VERSION"]:
    print(name, "=", env[name])

probe = """
import sys, torch, perevod
from perevod import Translator
translator = Translator.from_pretrained(device="cpu")
print("Python", sys.version.split()[0], "| torch", torch.__version__,
      "| perevod", perevod.__version__)
print("model:", translator.source)
"""
result = subprocess.run([*PYTHON, "-c", probe], env=env, capture_output=True, text=True)
print(result.stdout.strip() or result.stderr[-2000:])
```

<pre class="tfs-printed" markdown="0"><code>HF_HUB_OFFLINE = 1
HF_HUB_CACHE = /kaggle/working/tfs/rootfs/home/perevod/models
PYTHON_VERSION = 3.12.16
Python 3.12.16 | torch 2.14.1+cpu | perevod 0.3.1
model: xmarva/perevod-en-ru@4abc0d63e862ca99d2bd99cd1007e4a9fe47c358</code></pre>

Всё здесь из образа: Python 3.12, PyTorch, perevod и сама модель, которая загрузилась при выключенном Hub. У ноутбука версии Python и PyTorch свои, и грех этим не воспользоваться. Установим пакет из исходников, которые мы всё это время правили, переведём одни и те же предложения обоими способами и сравним.

```python
PIP_INSTALL = [sys.executable, "-m", "pip", "install", "-q"]
subprocess.run([*PIP_INSTALL, "./perevod[test,serve]"], check=True)
importlib.invalidate_caches()

import perevod
from perevod import Translator, decoding

DATA_REVISION = "540be5b93bf77cd0846b02d55f2558a5596887a9"
test_path = hf_hub_download("xmarva/tfs-tatoeba-en-ru", "data/test.parquet",
                            repo_type="dataset", revision=DATA_REVISION)
sentences = pd.read_parquet(test_path)["en"].sample(200, random_state=SEED).tolist()

translator = Translator.from_pretrained(device="cpu")
here = translator.translate(sentences)
print("this notebook: Python", sys.version.split()[0], "| torch", torch.__version__,
      "| perevod", perevod.__version__)

job = """
import json, sys
from perevod import Translator
sentences = json.load(sys.stdin)
translations = Translator.from_pretrained(device="cpu").translate(sentences)
print(json.dumps(translations, ensure_ascii=False))
"""
result = subprocess.run([*PYTHON, "-c", job], env=env, input=json.dumps(sentences),
                        capture_output=True, text=True, check=True)
there = json.loads(result.stdout)
same = 0
for a, b in zip(here, there, strict=True):
    if a == b:
        same += 1
print(f"identical translations: {same} of {len(sentences)}")
```

<pre class="tfs-printed" markdown="0"><code>this notebook: Python 3.13.15 | torch 2.11.0+cpu | perevod 0.3.1
identical translations: 200 of 200</code></pre>

Python другой, PyTorch другой, а переводы на этот раз совпали все до единого. Только этого никто не обещал.

От версии к версии вычислительные ядра PyTorch меняются, а с ними и порядок действий. Когда две гипотезы в лучевом поиске идут ноздря в ноздрю, победителя может назначить последняя цифра оценки. С образом можно больше не гадать, случится ли такое с вами.

Напоследок тем же способом запустим команду самого образа, то есть сервер, и зададим ему вопрос, на который он научился отвечать в версии 0.3.

(В Kaggle и Colab порт 8009 свободен, а на своей машине, возможно, придётся выбрать другой.)

```python
start_server = "from perevod.server import main; main(['--port', '8009'])"
server = subprocess.Popen([*PYTHON, "-c", start_server], env=env,
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for _ in range(120):  # up to a minute for the server to start
    try:
        health = requests.get("http://127.0.0.1:8009/health", timeout=1).json()
        break
    except requests.ConnectionError:
        time.sleep(0.5)
question = {"text": "Tom is afraid of the dark."}
answer = requests.post("http://127.0.0.1:8009/translate", json=question)
server.terminate()
server.wait()
print(health)
print(answer.json())
```

<pre class="tfs-printed" markdown="0"><code>{&#x27;status&#x27;: &#x27;ok&#x27;, &#x27;version&#x27;: &#x27;0.3.1&#x27;, &#x27;model&#x27;: &#x27;xmarva/perevod-en-ru@4abc0d63e862ca99d2bd99cd1007e4a9fe47c358&#x27;}
{&#x27;translation&#x27;: &#x27;Том боится темноты.&#x27;}</code></pre>

Образ работает. Не хватает только того, что Docker добавляет сверху: собственного дерева процессов, собственной сети и имени машины (за них отвечают namespaces), ограничений на процессор и память (cgroups) и корневой файловой системы, за пределы которой процессу не выглянуть.

У нашего приёма всё это общее с ноутбуком. Для проверки сойдёт, а держать так сервис нельзя. Распакованный образ занимает больше гигабайта, поэтому уберём его за собой:

```python
shutil.rmtree(ROOT)
```

## 8. Та же модель в браузере
{: id="8-the-same-model-in-a-browser"}

Образу нужна машина, а машине — тот, кто за неё заплатит. Чтобы просто показать такую маленькую модель, есть место подешевле: устройство самого посетителя.

Раньше для бесплатной демонстрации напрашивался Hugging Face Space с Gradio на бесплатном процессоре. В июле 2026 года порядки изменились. Теперь «Space с Gradio и Docker расходуют вычислительные ресурсы, и создать их можно только на платном тарифе», зато «статические Space бесплатны для всех»<sup class="cite">[<a href="#ref-11" id="cite-12" data-ref="11" aria-label="Источник 11: Hugging Face: Spaces overview and static Spaces.">11</a>]</sup>.

Статический Space умеет только раздавать файлы, HTML и JavaScript, но ничто не мешает одному из этих файлов оказаться моделью. [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) запускает модели ONNX в браузере с помощью WebAssembly, а perevod невелик: 38 МБ весов, которые в двух файлах ONNX разрастаются до 56 МБ (почему, скоро увидим). Страница один раз скачивает модель, и дальше каждый перевод считает процессор посетителя. Сервера нет, и всё, что вы набрали, остаётся на вашем устройстве.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/09/ru/browser-light.png" width="760" alt="Модель работает в браузере посетителя, а Space только раздаёт файлы. Статический Hugging Face Space отдаёт страницу, токенизатор в JSON и два файла ONNX, энкодер и один шаг декодера. В браузере токенизатор на JavaScript превращает текст в номера токенов, ONNX Runtime Web один раз запускает энкодер, а потом на каждом шаге поиска шаг декодера, и лучевой поиск на JavaScript выбирает перевод" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/09/ru/browser-dark.png" width="760" alt="Модель работает в браузере посетителя, а Space только раздаёт файлы. Статический Hugging Face Space отдаёт страницу, токенизатор в JSON и два файла ONNX, энкодер и один шаг декодера. В браузере токенизатор на JavaScript превращает текст в номера токенов, ONNX Runtime Web один раз запускает энкодер, а потом на каждом шаге поиска шаг декодера, и лучевой поиск на JavaScript выбирает перевод" loading="lazy">

В файле ONNX хранится граф вычислений, то есть операции сети вместе с её весами, и читать этот формат умеют многие программы. Нашей модели нужны два графа. **Энкодер** запускается один раз на предложение.

**Шаг декодера** принимает начатые гипотезы и возвращает для каждой логарифмы вероятностей следующего токена. Сам лучевой поиск из третьего урока остаётся за пределами графа: на JavaScript это цикл в сорок строк.

KV-кэша у шага нет, и всё уже написанное он каждый раз пересчитывает заново. На коротких предложениях это не так расточительно, как кажется, зато граф остаётся простым.

Экспортом занимается скрипт, который лежит в репозитории курса рядом с файлами страницы:

```python
write("space/export_onnx.py", '''
# Export perevod's model to the two ONNX graphs of the in-browser demo:
#   encoder.onnx: source ids -> memory
#   decoder.onnx: hypotheses, memory, source ids -> log-probabilities of the next token
# and the tokenizer, which the page loads as it is.
# Usage: python export_onnx.py --out model
import argparse
import logging
from pathlib import Path

import torch
from torch.export import Dim

from perevod import Translator, decoding


class Encoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, src):
        return self.model.encode(src)


class DecoderStep(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, tgt, memory, src):
        return self.model.decode(tgt, memory, src)[:, -1].log_softmax(-1)


def main():
    parser = argparse.ArgumentParser(description="Export perevod's model to ONNX")
    parser.add_argument("--out", default="model")
    out = Path(parser.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    logging.getLogger("torch.onnx").setLevel(logging.ERROR)  # the exporter is chatty
    translator = Translator.from_pretrained(device="cpu")
    model = translator.model
    _, bos, _ = decoding.special_ids(translator.tokenizer)
    ids = decoding.source_ids(translator.tokenizer, "Tom is afraid of the dark.", 256)
    src = torch.tensor([ids, ids])  # two rows, three target tokens: any sizes above one do
    tgt = torch.tensor([[bos, bos, bos], [bos, bos, bos]])
    batch = Dim("batch")
    source = Dim("source", max=256)  # the model's positions
    target = Dim("target", max=256)
    # export leaves a module in the mode it found it in, and a new module starts in training
    # mode: without eval() the wrappers would switch the model's dropout back on afterwards
    encoder = Encoder(model).eval()
    step = DecoderStep(model).eval()
    with torch.no_grad():
        memory = model.encode(src)
        torch.onnx.export(encoder, (src,), out / "encoder.onnx", input_names=["src"],
                          output_names=["memory"], external_data=False, verbose=False,
                          dynamic_shapes={"src": {0: batch, 1: source}})
        torch.onnx.export(step, (tgt, memory, src), out / "decoder.onnx",
                          input_names=["tgt", "memory", "src"], output_names=["logp"],
                          external_data=False, verbose=False,
                          dynamic_shapes={"tgt": {0: batch, 1: target},
                                          "memory": {0: batch, 1: source},
                                          "src": {0: batch, 1: source}})
    translator.tokenizer.save(str(out / "tokenizer.json"))  # the page needs it too
    for path in sorted(out.glob("*.onnx")):
        print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
''')
```

```python
ONNX = ["onnx==1.19.1", "onnxscript==0.7.2", "onnxruntime==1.31.1"]
subprocess.run([*PIP_INSTALL, *ONNX], check=True)
result = subprocess.run([sys.executable, "space/export_onnx.py", "--out", "space/model"],
                        capture_output=True, text=True, check=True)
print(result.stdout.strip())
```

<pre class="tfs-printed" markdown="0"><code>decoder.onnx: 29.6 MB
encoder.onnx: 26.3 MB</code></pre>

В PyTorch матрица эмбеддингов у энкодера и декодера общая, а здесь каждый файл несёт собственную копию, оттого вместе они и тяжелее весов. `Dim` сообщает экспорту, какие размеры могут меняться от вызова к вызову: число гипотез, длина исходного предложения и длина уже написанного перевода.

Прежде чем подпускать графы к браузеру, проверим, что они считают то же, что и PyTorch. У ONNX Runtime есть пакет для Python с тем же движком:

```python
import onnxruntime as ort

encoder = ort.InferenceSession("space/model/encoder.onnx")
decoder = ort.InferenceSession("space/model/decoder.onnx")
pad_id, bos_id, eos_id = decoding.special_ids(translator.tokenizer)

src = torch.tensor([decoding.source_ids(translator.tokenizer, sentences[0], 256)])
tgt = torch.tensor([[bos_id]])
with torch.no_grad():
    memory = translator.model.encode(src)
    expected = translator.model.decode(tgt, memory, src)[:, -1].log_softmax(-1).numpy()
onnx_memory = encoder.run(None, {"src": src.numpy()})[0]
got = decoder.run(None, {"tgt": tgt.numpy(), "memory": onnx_memory, "src": src.numpy()})[0]
print("largest difference in log-probabilities:", float(np.abs(got - expected).max()))
print("the same first token:", int(got.argmax()) == int(expected.argmax()))
```

<pre class="tfs-printed" markdown="0"><code>largest difference in log-probabilities: 7.62939453125e-06
the same first token: True</code></pre>

Расхождения сидят в пятом или шестом знаке после запятой: арифметика та же, порядок действий другой. Важнее, совпадут ли переводы. Снова напишем лучевой поиск третьего урока, на этот раз поверх двух графов и шаг за шагом так, как это делает JavaScript на странице. Каждая гипотеза подаётся заново целиком, а выживают четыре лучших продолжения:

```python
def length_penalty(length, alpha=0.6):
    return ((5 + length) / 6) ** alpha


def onnx_translate(sentence, beam_size=4, max_tokens=128):
    ids = decoding.source_ids(translator.tokenizer, sentence, 256)
    src = np.array([ids], dtype=np.int64)
    memory = encoder.run(None, {"src": src})[0]
    beams = [([bos_id], 0.0)]
    finished = []
    for _ in range(max_tokens):
        n = len(beams)
        tgt = np.array([tokens for tokens, score in beams], dtype=np.int64)
        feeds = {"tgt": tgt, "memory": np.repeat(memory, n, axis=0),
                 "src": np.repeat(src, n, axis=0)}
        logp = decoder.run(None, feeds)[0]
        candidates = []
        for (tokens, score), row in zip(beams, logp):
            for token in np.argsort(-row, kind="stable")[:beam_size]:
                candidates.append((tokens + [int(token)], score + float(row[token])))
        candidates.sort(key=lambda candidate: candidate[1], reverse=True)
        beams = []
        for tokens, score in candidates:
            if tokens[-1] == eos_id:
                finished.append((tokens, score))
            else:
                beams.append((tokens, score))
            if len(beams) == beam_size:
                break
        if len(finished) >= beam_size or not beams:
            break
    pool = finished or beams
    best, best_score = pool[0][0], -math.inf
    for tokens, score in pool:
        normalized = score / length_penalty(len(tokens) - 1)
        if normalized > best_score:
            best, best_score = tokens, normalized
    return translator.tokenizer.decode([token for token in best[1:] if token != eos_id])


start = time.time()
through_onnx = []
for sentence in sentences:
    through_onnx.append(onnx_translate(sentence))
same = 0
for a, b in zip(here, through_onnx, strict=True):
    if a == b:
        same += 1
seconds = time.time() - start
print(f"identical to the package: {same} of {len(sentences)}, in {seconds:.0f} s")
for sentence, translation in list(zip(sentences, through_onnx))[:3]:
    print(sentence, "->", translation)
```

<pre class="tfs-printed" markdown="0"><code>identical to the package: 200 of 200, in 35 s
The novel has been translated into German. -&gt; Роман был переведён на немецкий.
I wonder why you never told me about it. -&gt; Интересно, почему ты никогда мне об этом не рассказывал.
Arguing is no way to go about it. -&gt; И спорить об этом нет.</code></pre>

Слово в слово. Сама страница состоит из трёх маленьких файлов в папке [`space/`](https://github.com/mlsamurai/transformers-from-scratch/tree/main/space) репозитория курса, и собственно страницей занят лишь один из них.

`translate.js` повторяет на JavaScript функцию, которую вы только что видели. В `tokenizer.js` заново написан токенизатор первого урока, чей `tokenizer.json` страница загружает как есть. При переписывании нашлась ловушка, о которой полезно знать.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Ловушка</p>

Токенизатор режет текст на слова регулярным выражением `\w+`. В библиотеке на Rust, на которой держатся `tokenizers` от Hugging Face, `\w` означает букву любого алфавита. JavaScript же понимает под ним одни `[A-Za-z0-9_]`, даже с флагом Unicode, и слово вроде «naïve» или «Москва» рассыпалось бы на куски.
</div>

Поэтому версия на JavaScript перечисляет классы знаков явно, `[\p{Alphabetic}\p{M}\p{Nd}\p{Pc}\p{Join_Control}]`, а скрипт в той же папке сверяет её с оригиналом на каждом английском предложении тестовой части, номер за номером.

Остальное берёт на себя статический Space. Ему нужен `README.md`, в заголовке которого сказано `sdk: static`, и загружают его вместе с двумя графами:

```bash
python space/export_onnx.py --out space/model
hf upload xmarva/perevod space . --repo-type space
```

Вот готовая страница, [xmarva/perevod](https://huggingface.co/spaces/xmarva/perevod):

<img class="tfs-figure" src="/assets/posts/tfs/09/space.png" width="700" alt="Страница perevod на Hugging Face Spaces. В поле вписано английское предложение «My brother lives in a small town by the sea.», под ним перевод «Мой брат живёт в маленьком городке у моря.» и время, за которое с ним справилось это устройство. Ниже пометка, что модель работает на устройстве посетителя и набранный текст с него никуда не уходит, и четыре предложения для примера" loading="lazy">

При первом визите два графа скачиваются, и браузер их сохраняет. После этого страница работает без сети, а перевод, на каком бы устройстве её ни открыли, занимает примерно столько же, сколько в этом ноутбуке. Переводить лучше, чем здесь, модель там, конечно, не станет: она та же самая, с теми же ограничениями, что перечислены в её карточке.

Итак, одну модель мы выпустили двумя способами, и у каждого своё дело. Образ нужен, чтобы она работала сервисом: на каждом сервере те же байты, проверить их может кто угодно, а при запуске случаю не остаётся места.

Страница нужна, чтобы показывать модель людям: бесплатно, без посторонних глаз и в меру сил того устройства, с которого пришёл посетитель. Образ и страница сделаны из одних и тех же весов на одном и том же коммите, и то и другое сверено с пакетом, перевод за переводом.

## 9. Выпуск 0.3.1
{: id="9-release-031"}

Перед выпуском прогоним быстрые тесты. Один из них теперь проверяет, что сервер называет свою модель:

```python
!cd perevod && {sys.executable} -m pytest -q -p no:cacheprovider -m "not slow" --color=no
```

<pre class="tfs-printed" markdown="0"><code>........................                                                 [100%]
24 passed, 2 deselected in 6.97s
</code></pre>

Выпуск состоит из коммита и тега `perevod-v0.3.1`, а образом станет то, что соберёт из них CI. Остаётся последняя проверка: совпадают ли файлы, которые ноутбук писал и правил, с файлами выпуска?

Важны только те файлы, которые попадают в образ, то есть контекст сборки, и ещё файл рабочего процесса. Lock-файлы сравниваем без первых строк, куда uv записывает свою команду, потому что у нас в неё входит лишний `--exclude-newer`:

```python
RELEASE = "perevod-v0.3.1"
subprocess.run(["git", "fetch", "-q", "--depth", "1", "origin", "tag", RELEASE], check=True)
listed = subprocess.run(["git", "ls-tree", "-r", "--name-only", RELEASE, "perevod"],
                        capture_output=True, text=True, check=True).stdout.split()
IMAGE_FILES = {"Dockerfile", ".dockerignore", "requirements.lock", "build.lock",
               "pyproject.toml", "README.md"}
context = [".github/workflows/image.yml"]
for name in listed:
    if name.startswith("perevod/src/") or name.removeprefix("perevod/") in IMAGE_FILES:
        context.append(name)


def without_command(text):
    lines = []
    for line in text.splitlines():
        if not line.startswith("#    uv pip compile"):
            lines.append(line)
    return lines


different = []
for name in context:
    released = subprocess.run(["git", "show", f"{RELEASE}:{name}"], capture_output=True,
                              text=True, check=True).stdout
    if without_command(Path(name).read_text()) != without_command(released):
        different.append(name)
print(len(context), "files compared, different:", different or "none")
```

<pre class="tfs-printed" markdown="0"><code>15 files compared, different: none</code></pre>

Ноутбук файл за файлом воссоздал всё, из чего сделан выпуск, а CI превратил это в `ghcr.io/xmarva/perevod:0.3.1`, тот самый образ, который мы разобрали в разделе 7. На своей машине запустите его так:

```bash
docker run --rm -p 8000:8000 ghcr.io/xmarva/perevod:0.3.1
curl localhost:8000/health
```

По меркам седьмого урока 0.3.1 — это **патч**: код пакета тот же, что в 0.3.0, изменилось только то, как собирают образ. Закрепите образ дайджестом, и через год он будет переводить так же, как сегодня, на любой машине, где есть Docker, с сетью или без неё. Ради этого урок и затевался.

## Источники
{: id="references"}

1. {:#ref-1} [NumPy 2.0.0 release notes](https://numpy.org/doc/stable/release/2.0.0-notes.html); та же ошибка на практике: [PyTorch issue #129310](https://github.com/pytorch/pytorch/issues/129310#issuecomment-2185605356). <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Python Packaging User Guide: [install_requires vs requirements files](https://packaging.python.org/en/latest/discussions/install-requires-vs-requirements/). <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Stufft, D. (2013). [setup.py vs requirements.txt](https://caremad.io/posts/2013/07/setup-vs-requirement/). *Абстрактные и конкретные зависимости.* <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} pip: [secure installs and hash-checking mode](https://pip.pypa.io/en/stable/topics/secure-installs/); uv: [`uv pip compile`](https://docs.astral.sh/uv/reference/cli/#uv-pip-compile) и [using uv with PyTorch](https://docs.astral.sh/uv/guides/integration/pytorch/). <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} [docker-library FAQ](https://github.com/docker-library/faq) и документация Docker: [build best practices](https://docs.docker.com/build/building/best-practices/), о тегах и дайджестах. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} [reproducible-builds.org](https://reproducible-builds.org/docs/definition/), определение и [`SOURCE_DATE_EPOCH`](https://reproducible-builds.org/docs/source-date-epoch/). <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} BuildKit: [reproducible builds](https://github.com/moby/buildkit/blob/master/docs/build-repro.md); Docker: [image exporter options](https://docs.docker.com/build/exporters/image-registry/). <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} [PEP 552: Deterministic pycs](https://peps.python.org/pep-0552/); [py_compile](https://docs.python.org/3/library/py_compile.html). <a class="ref-back" href="#cite-9" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} GitHub: [publishing Docker images](https://docs.github.com/en/actions/tutorials/publish-packages/publish-docker-images) и [the Container registry](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry). <a class="ref-back" href="#cite-10" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} Python: [tarfile extraction filters](https://docs.python.org/3/library/tarfile.html#tarfile-extraction-filter); динамический загрузчик: [ld.so(8)](https://man7.org/linux/man-pages/man8/ld.so.8.html). <a class="ref-back" href="#cite-11" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} Hugging Face: [Spaces overview](https://huggingface.co/docs/hub/spaces-overview) и [static Spaces](https://huggingface.co/docs/hub/spaces-sdks-static). <a class="ref-back" href="#cite-12" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Open Container Initiative: [image specification](https://github.com/opencontainers/image-spec) (индекс, манифест, конфигурация, слои, дескрипторы) и [distribution specification](https://github.com/opencontainers/distribution-spec/blob/main/spec.md).
13. {:#ref-13} [huggingface_hub environment variables](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables) (`HF_HUB_CACHE`, `HF_HUB_OFFLINE`).
14. {:#ref-14} PyTorch: [exporting to ONNX](https://docs.pytorch.org/docs/stable/onnx_export.html); [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/).
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformers-from-scratch-08-serving/">← Урок 8. Превращаем трансформер в сервис на FastAPI</a></p>

{% endraw %}
