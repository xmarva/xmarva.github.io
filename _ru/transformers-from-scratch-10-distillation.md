---
layout: post
lang: ru
permalink: /ru/blog/2027/transformers-from-scratch-10-distillation/
title: "Как улучшить переводчик дистилляцией и новыми данными"
date: 2027-01-01 09:10:00
description: "Маленькая модель переводит лучше, если доучить её на переводах большой. Проверяем это на двух миллионах предложений и смотрим, какие ошибки она при этом перенимает"
tags: [transformers-from-scratch, knowledge-distillation, synthetic-data, machine-translation, pytorch]
categories: machine-learning
thumbnail: /assets/posts/tfs/10/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/tfs/10/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Трансформеры с нуля до продакшена</strong> · урок 10 из 10 · <a href="/teaching/transformers-from-scratch/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformers-from-scratch-10-model-distillation">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformers-from-scratch/blob/main/notebooks/colab/10_distillation.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformers-from-scratch">код на GitHub</a></p>

Firefox переводит страницы прямо на вашем устройстве и никуда их не отправляет. Большую модель туда не поставишь. Когда Mozilla в 2022 году рассказала о своём переводчике, его файл для английского и португальского занимал 17 МБ. Учился этот переводчик у другого, который в 47 раз больше.

Большая модель перевела огромное количество предложений, и на этих переводах обучили маленькую<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Pavlov, E. (2022). Training efficient neural network models for Firefox Translations. Mozilla Hacks. Как это устроено сейчас: mozilla/translations.">1</a>]</sup>. (Весов у большой всего в двенадцать раз больше. Остальная разница оттого, что каждый вес маленькой хранят в 8 битах.)

Это называется **дистилляция**. Большую модель называют **учителем**, маленькую **учеником**.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/ru/hero-light.png" width="760" alt="Учитель и ученик из Mozilla, переводчики с английского на португальский. Площадь квадратов соответствует размеру файлов. Учитель занимает 798 мегабайт и получает 52,5 BLEU, ученик занимает 17 мегабайт и получает 50,7. Учитель переводит предложения, а ученик учится на его переводах" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/ru/hero-dark.png" width="760" alt="Учитель и ученик из Mozilla, переводчики с английского на португальский. Площадь квадратов соответствует размеру файлов. Учитель занимает 798 мегабайт и получает 52,5 BLEU, ученик занимает 17 мегабайт и получает 50,7. Учитель переводит предложения, а ученик учится на его переводах" loading="lazy">

Нашему переводчику учитель тоже не помешает. На пятом уроке мы переделали ему архитектуру, на шестом целый час подбирали настройки, и каждый раз COMET сдвигалась на несколько тысячных.

Весов у модели по-прежнему 9,6 миллиона. Дайте ей *Carrots are good for the eyesight*, то есть «морковь полезна для зрения», и она напишет «Морковь полезна для землетрясения». Ну да, почти.

Что обычно делают с маленькой моделью, когда хочется лучше? Учат подольше, берут побольше, усредняют последние чекпоинты (веса, сохранённые по ходу обучения) или запускают сразу несколько моделей. Ещё можно найти новые данные. А если их нет, пусть их напишет большая модель.

Почти на всё это уходят часы работы видеокарты, а с чего начать, обычно не говорят. Поэтому попробуем всё на одном переводчике, с одним и тем же тестом, и посмотрим, что сколько даёт.

**Что мы сделаем**

1. Попросим учителя перевести несколько предложений и прочитаем переводы, пока на них никто не учится.
2. Выясним, почему у одного английского предложения девятнадцать русских переводов и что будет, если оставить один.
3. Обучим маленькую модель на переводах людей, потом добавим к ним переводы учителя для тех же предложений, а потом ещё 1,63 миллиона новых.
4. Напишем дистилляцию с мягкими метками и температурой. Учителем станут три модели этого курса.
5. Попробуем ансамбль, усреднение чекпоинтов и ученика побольше.
6. Сравним результат с учителем, с NLLB и с Qwen2.5 и засечём время на обычном процессоре.
7. Поищем, чему ученик научился у учителя зря.

**Что понадобится**: видеокарта. В Kaggle её включают в меню *Settings → Accelerator → GPU T4 x2*, а в Colab в меню *Runtime → Change runtime type → T4 GPU*.

На двух видеокартах Kaggle ноутбук работает час с четвертью. В Colab видеокарта одна, так что рассчитывайте на два часа. Начинаем с модели шестого урока, а всё, что нужно, ноутбук скачает сам.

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
import os
import queue
import random
import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file, save_file
from tfs import decoding, training
from tfs.comet import Comet
from tfs.modern import Seq2Seq
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.utils import logging as transformers_logging

if importlib.util.find_spec("sacrebleu") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "sacrebleu"])
import sacrebleu

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you train in full
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda" or SMOKE, "This lesson trains several models: switch to a GPU."
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Кто будет учителем
{: id="1-who-will-be-the-teacher"}

Учитель должен переводить лучше ученика. Ну и нужно, чтобы вам разрешали им пользоваться.

Наш учитель называется [opus-mt-en-ru](https://huggingface.co/Helsinki-NLP/opus-mt-en-ru), с ним мы сравниваем свою модель ещё с третьего урока. Это трансформер из Хельсинки с 77 миллионами весов. Обучали его на 51 миллионе пар предложений, лицензия Apache 2.0. У ученика весов в восемь раз меньше, а прочитал он меньше раз в сто.

Если берёте в учителя коммерческий API, сначала прочитайте условия. [OpenAI](https://openai.com/policies/terms-of-use/), например, не разрешает делать на ответах своих моделей конкурирующую модель.

Вот как всё это устроено в Mozilla, от первого шага до последнего ([их документация](https://github.com/mozilla/translations/blob/main/docs/training/pipeline-steps.md)):

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/ru/pipeline-light.png" width="760" alt="Шесть шагов обучения переводчика в Mozilla. Почистить параллельные данные. Обучить маленькую модель обратного направления и перевести ею португальские тексты. Обучить больших учителей. Дать им перевести параллельные данные и ещё больше английских текстов. Выбросить худшие переводы. Обучить ученика на остальных и сохранить его веса в 8 битах" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/ru/pipeline-dark.png" width="760" alt="Шесть шагов обучения переводчика в Mozilla. Почистить параллельные данные. Обучить маленькую модель обратного направления и перевести ею португальские тексты. Обучить больших учителей. Дать им перевести параллельные данные и ещё больше английских текстов. Выбросить худшие переводы. Обучить ученика на остальных и сохранить его веса в 8 битах" loading="lazy">

Данные мы почистили ещё на первом уроке, да и учителя кто-то уже обучил до нас. Так что начинаем сразу с шага 4.

Кавычки и тире учитель ставит как ему привычно. Поэтому всё, что он пишет, прогоняем через нормализацию из первого урока, и переводы становятся похожи на наши данные:

```python
transformers_logging.disable_progress_bar()
TEACHER = "Helsinki-NLP/opus-mt-en-ru"
teacher_tokenizer = AutoTokenizer.from_pretrained(TEACHER)
teacher = AutoModelForSeq2SeqLM.from_pretrained(TEACHER).to(device).eval()
if device == "cuda":
    teacher = teacher.half()  # 16-bit weights: faster, and the same translations
print("weights:", round(sum(p.numel() for p in teacher.parameters()) / 1e6, 1), "million")

QUOTES = {"«": '"', "»": '"', "„": '"', "“": '"', "”": '"', "‘": "'", "’": "'", "–": "—"}


def normalize(text):
    text = unicodedata.normalize("NFKC", text)
    text = "".join([char for char in text if unicodedata.category(char) != "Mn"])
    for fancy, plain in QUOTES.items():
        text = text.replace(fancy, plain)
    text = re.sub(r"\s+-\s+", " — ", text)  # " - " is a dash
    return re.sub(r"\s+", " ", text).strip()


@torch.no_grad()
def ask_teacher(sentences, batch_size=128):
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
    translations = [None] * len(sentences)
    for start in range(0, len(order), batch_size):
        rows = order[start : start + batch_size]  # similar lengths in one batch
        batch = teacher_tokenizer([sentences[i] for i in rows], return_tensors="pt",
                                  padding=True).to(device)
        output = teacher.generate(**batch, num_beams=4, max_new_tokens=128)
        texts = teacher_tokenizer.batch_decode(output, skip_special_tokens=True)
        for i, text in zip(rows, texts):
            translations[i] = normalize(text)
    return translations
```

<pre class="tfs-printed" markdown="0"><code>weights: 76.7 million</code></pre>

Прежде чем учить модель на чужих переводах, почитайте их. Возьмём восемь предложений. В последнем столбце я пересказала по-английски, что написал учитель. Это для тех, кто не знает русского, вам он не понадобится.

```python
PROBES = {
    "The train had already left when we got to the station.": "the same",
    "You will understand it when you have children of your own.": "the same",
    "My mother is a doctor and she hates hospitals.": "the same",
    "I missed you at the party.": "I was longing for you at the party",
    "Tom is a bit under the weather.": "Tom is a little below the weather",
    "He has a chip on his shoulder.": "there is a microchip on his shoulder",
    "Let me sleep on it.": "allow me to get some sleep",
    "Queen Elizabeth I passed away in 1603.": "Queen Elizabeth Me died in 1603",
}
written = ask_teacher(list(PROBES))
table(pd.DataFrame({"English": list(PROBES), "the teacher": written,
                    "what it means": list(PROBES.values())}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">the teacher</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">what it means</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The train had already left when we got to the station.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Поезд уже ушел, когда мы приехали на станцию.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the same</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">You will understand it when you have children of your own.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты поймешь это, когда у тебя будут собственные дети.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the same</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">My mother is a doctor and she hates hospitals.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Моя мать — врач, и она ненавидит больницы.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the same</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I missed you at the party.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я скучал по тебе на вечеринке.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I was longing for you at the party</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom is a bit under the weather.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том немного под погодой.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom is a little below the weather</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">He has a chip on his shoulder.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У него чип на плече.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">there is a microchip on his shoulder</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Let me sleep on it.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Позволь мне поспать.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">allow me to get some sleep</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Queen Elizabeth I passed away in 1603.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Королева Елизавета Я умерла в 1603 году.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Queen Elizabeth Me died in 1603</td></tr></tbody></table></div>

Переводчик хороший, но очень уж буквальный. Обычные предложения в основном удаются, а их большинство.

Идиомы он переводит слово за словом. *A chip on his shoulder* говорят о человеке, который на всех обижен, а тут у него чип на плече. *Let me sleep on it* значит «дайте подумать до утра», а учитель решил, что кому-то пора спать. Ну и королева. Номер Елизаветы I он принял за английское местоимение *I*, и получилась «Королева Елизавета Я».

Запомните Тома. *Under the weather* значит, что ему нездоровится, а в переводе он «немного под погодой». В конце урока мы встретим его снова, уже у ученика.

Ещё надо узнать, быстро ли учитель работает, ведь переводить ему придётся много:

```python
english = pd.read_parquet(hf_hub_download("xmarva/tfs-tatoeba-en-ru", "data/train.parquet",
                                          repo_type="dataset")).en.drop_duplicates()
sample = list(english.sample(40 if SMOKE else 2_000, random_state=SEED))
start = time.perf_counter()
ask_teacher(sample)
speed = len(sample) / (time.perf_counter() - start)
print(f"the teacher translates {speed:.0f} sentences a second")
print(f"two million sentences: {2_000_000 / speed / 3600:.1f} hours")
```

<pre class="tfs-printed" markdown="0"><code>the teacher translates 259 sentences a second
two million sentences: 2.1 hours</code></pre>

Для урока это слишком долго. Поэтому я запустила учителя в Kaggle заранее, с той же функцией и теми же настройками, и выложила переводы на Hub.

Сначала он перевёл 360 тысяч разных английских предложений из наших обучающих данных, тех самых, которые люди уже перевели. А потом ещё 1,63 миллиона с [Tatoeba](https://tatoeba.org), то есть все тамошние английские предложения до 40 слов, которых нет ни в обучающих данных, ни в валидации, ни в тесте.

Перевод для них искать не пришлось, хватило английского текста, а его сколько угодно. Этим дистилляция и хороша. В обычных обучающих данных английское предложение без перевода бесполезно. А тут учитель его перевёл, и вот вам готовая пара.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/ru/data-light.png" width="760" alt="Три части обучающих данных в одном масштабе. Люди перевели 508 тысяч пар. Учитель ещё раз перевёл те же английские предложения, это 360 тысяч пар. И ещё 1,63 миллиона новых" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/ru/data-dark.png" width="760" alt="Три части обучающих данных в одном масштабе. Люди перевели 508 тысяч пар. Учитель ещё раз перевёл те же английские предложения, это 360 тысяч пар. И ещё 1,63 миллиона новых" loading="lazy">

```python
del teacher  # its translations are all we need from now on
torch.cuda.empty_cache()

tokenizer_path = hf_hub_download("xmarva/tfs-bpe-en-ru-16k", "tokenizer.json")
tokenizer = Tokenizer.from_file(tokenizer_path)


def from_hub(repo, name):
    path = hf_hub_download(repo, f"data/{name}.parquet", repo_type="dataset")
    return pd.read_parquet(path)


PAIRS, TEACHER_DATA = "xmarva/tfs-tatoeba-en-ru", "xmarva/tfs-distillation-en-ru"
people = from_hub(PAIRS, "train")
valid, test = from_hub(PAIRS, "validation"), from_hub(PAIRS, "test")
same = from_hub(TEACHER_DATA, "same_sentences")  # people's English, the teacher's Russian
new = from_hub(TEACHER_DATA, "new_sentences")  # new English, the teacher's Russian

held_out = set(valid.en) | set(test.en)
assert not held_out & set(new.en), "a test sentence among the new ones"
for name, pile in [("people", people), ("same sentences", same), ("new sentences", new)]:
    print(f"{name}: {len(pile):,} pairs")
table(new.sample(6, random_state=SEED))
```

<pre class="tfs-printed" markdown="0"><code>people: 508,093 pairs
same sentences: 359,517 pairs
new sentences: 1,630,968 pairs</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">en</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ru</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">We&#x27;ll talk about it when I get back.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы поговорим об этом, когда я вернусь.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The All Blacks are the best rugby union team in the world.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Все чернокожие — лучшая команда регби в мире.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">That&#x27;s nothing but a lie!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Это не что иное, как ложь!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Please speak Berber.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Пожалуйста, говорите по-берберски.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom apparently enjoys doing that.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Тому, очевидно, нравится это делать.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Sami lives in a shelter.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Сами живут в приюте.</td></tr></tbody></table></div>

Это шесть пар наугад. Посмотрите на вторую. All Blacks — это сборная Новой Зеландии по регби.

Учитель написал, что лучшая команда в мире — «все чернокожие». В последней паре имя Sami он прочитал как «сами», и теперь они живут в приюте.

Два миллиона пар никто читать не станет. Зато в них можно кое-что посчитать, например предложения. Если в английском тексте их два, сколько будет в русском?

```python
TITLES = r"\b(?:Mr|Mrs|Ms|Dr|St)\."


def count_sentences(texts):
    return texts.str.replace(TITLES, "", regex=True).str.count(r"[.!?…]+(?=[\"')\s]|$)")


rows = []
for name, pile in [("people", people), ("same sentences", same), ("new sentences", new)]:
    in_english, in_russian = count_sentences(pile.en), count_sentences(pile.ru)
    two_or_more = in_english > 1
    fewer = two_or_more & (in_russian < in_english)
    short = fewer & (pile.ru.str.len() < 0.65 * pile.en.str.len())
    rows.append({"pile": name, "pairs with 2 sentences or more": two_or_more.sum(),
                 "fewer in Russian": fewer.sum() / two_or_more.sum(),
                 "fewer, and a third shorter": short.sum() / two_or_more.sum()})
display(table(pd.DataFrame(rows), digits=2))
table(same[count_sentences(same.ru) < count_sentences(same.en)].sample(6, random_state=0))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">pile</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">pairs with 2 sentences or more</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">fewer in Russian</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">fewer, and a third shorter</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7,481</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.09</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">same sentences</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5,853</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.69</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.19</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">new sentences</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40,501</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td></tr></tbody></table></div>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">en</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ru</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">There is no time. Your sword is enough.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Времени нет, достаточно твоего меча.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">We&#x27;re going to the beach. Are you coming?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мы едем на пляж.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Everything artificial that breaks the laws of nature dies sooner or later anyway. Only nature&#x27;s creations can be eternal.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Всё искусственное, что нарушает законы природы, рано или поздно умирает, только творение природы может быть вечным.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Relax. He&#x27;s just teasing you.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Расслабься, он просто дразнит тебя.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">No news is good news. If you haven&#x27;t heard from your son it&#x27;s because he&#x27;s doing well.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Если вы не слышали о сыне, то это потому, что у него все хорошо.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">He is ill. That is why he is not here.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Он болен, поэтому его здесь нет.</td></tr></tbody></table></div>

Люди в девяти случаях из десяти сохраняют все предложения. У учителя в двух случаях из трёх их становится меньше. Чаще всего он просто соединяет их запятой, как в первом примере, и по-русски это нормально.

Но посмотрите на второй. В конце там *Are you coming?*, «Вы с нами?», а в переводе только «Мы едем на пляж». В пятом пропало *No news is good news*, то есть «нет новостей — хорошая новость».

Если перевод ещё и на треть короче английского текста, что-то, скорее всего, потерялось. Из пар, где в английском тексте хотя бы два предложения, такая примерно каждая пятая.

Если взять все два миллиона, предложений стало меньше в одной паре из шестидесяти, и это вместе с безобидными запятыми. Стоит ли такие пары выбрасывать? Я тоже не знала. Поэтому один ученик получит данные без них:

```python
def lost_a_sentence(pile):
    return count_sentences(pile.ru) < count_sentences(pile.en)


thrown_out = lost_a_sentence(same).sum() + lost_a_sentence(new).sum()
print(f"thrown out: {thrown_out:,} pairs of {len(same) + len(new):,}")
```

<pre class="tfs-printed" markdown="0"><code>thrown out: 31,263 pairs of 1,990,485</code></pre>

## 2. Девятнадцать переводов или один
{: id="2-nineteen-translations-or-one"}

Предложение *You did that on purpose* встречается в обучающих данных девятнадцать раз, и все девятнадцать переводов разные:

```python
SENTENCE = "You did that on purpose."
theirs = list(people[people.en == SENTENCE].ru)
print(f"people, {len(theirs)} times:")
for translation in theirs:
    print("   ", translation)
print("the teacher:")
print("   ", same[same.en == SENTENCE].ru.iloc[0])
```

<pre class="tfs-printed" markdown="0"><code>people, 19 times:
    Ты это нарочно сделал.
    Ты сделал это специально.
    Вы сделали это нарочно.
    Ты сделала это нарочно.
    Ты сделал это нарочно.
    Вы сделали это намеренно.
    Ты сделал это намеренно.
    Ты сделала это намеренно.
    Ты сделала это специально.
    Вы сделали это специально.
    Ты нарочно это сделал.
    Вы нарочно это сделали.
    Ты специально это сделал.
    Вы специально это сделали.
    Вы это нарочно сделали.
    Ты нарочно это сделала.
    Ты специально это сделала.
    Ты это специально сделала.
    Вы это специально сделали.
the teacher:
    Ты сделал это нарочно.</code></pre>

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/ru/modes-light.png" width="760" alt="Одно английское предложение и его переводы. Люди на Tatoeba перевели «You did that on purpose» девятнадцатью способами: на ты и на вы, мужчине и женщине, со словами «нарочно», «намеренно» и «специально». Учитель каждый раз пишет одно и то же" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/ru/modes-dark.png" width="760" alt="Одно английское предложение и его переводы. Люди на Tatoeba перевели «You did that on purpose» девятнадцатью способами: на ты и на вы, мужчине и женщине, со словами «нарочно», «намеренно» и «специально». Учитель каждый раз пишет одно и то же" loading="lazy">

И все правильные. По-английски не видно, на ты вы или на вы, с одним человеком говорите или с несколькими, мужчина это или женщина. А по-русски приходится выбирать.

Вот люди и записали все варианты. Модель при обучении видит одно и то же английское предложение то с одним переводом, то с другим. И лучшее, что она может сделать, это дать каждому понемногу вероятности.

Учитель записывает только самый вероятный, по его мнению, перевод. То есть каждый раз один и тот же.

```python
versions = people.groupby("en").ru.nunique()
ambiguous = versions[versions > 1].index
share = people.en.isin(ambiguous).mean()
print(f"English sentences with several translations: {len(ambiguous) / len(versions):.0%}")
print(f"training pairs that belong to them: {share:.0%}")

FRIEND = r"\b(?:ты|тебя|тебе|тобой|тво[йяеёи]|твоего|твоей|твоих|твоим|твою)\b"
STRANGER = r"\b(?:вы|вас|вам|вами|ваш[аеи]?|вашего|вашей|ваших|вашим|вашу)\b"


def friendly(texts):  # of the sentences that say "you", the share that say it to a friend
    texts = pd.Series(list(texts))
    to_friend = texts.str.contains(FRIEND, case=False).sum()
    to_stranger = texts.str.contains(STRANGER, case=False).sum()
    return to_friend / max(1, to_friend + to_stranger)


print('"you" said as to a friend:')
print(f"people {friendly(people.ru):.0%}, the teacher {friendly(same.ru):.0%}")
```

<pre class="tfs-printed" markdown="0"><code>English sentences with several translations: 28%
training pairs that belong to them: 49%
&quot;you&quot; said as to a friend:
people 57%, the teacher 84%</code></pre>

Половина наших обучающих пар относится как раз к таким предложениям. А что с ними делает учитель, видно в последней строчке.

Люди пишут «ты» чуть чаще, чем «вы». Учитель тыкает почти всем.

Так что же лучше, девятнадцать переводов или один? Для маленькой модели есть хороший довод в пользу одного.

Так дистиллировать переводчики придумали в 2016 году Юн Ким и Александр Раш. Они предположили, что при девятнадцати переводах маленькая модель тратит свои немногие параметры на все варианты сразу, а при одном может потратить их на один хороший<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Kim, Y., Rush, A. M. (2016). Sequence-Level Knowledge Distillation. EMNLP. Training a translator on a bigger translator&#x27;s output.">2</a>]</sup>. Их маленькая модель переводила почти не хуже большой, причём без лучевого поиска.

С этим объяснением согласны не все. Позже Митчелл Гордон и Кевин Ду проверили, не в том ли дело, что данные просто становятся проще. Решили, что в их опытах вряд ли, и предложили другое: переводы учителя работают как дополнительные данные<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Gordon, M. A., Duh, K. (2019). Explaining Sequence-Level Knowledge Distillation as Data-Augmentation for Neural Machine Translation.">3</a>]</sup>.

Мы можем проверить и то и другое. Если помогает простота, то ученик, который читает *только* переводы учителя, обойдёт того, кто читает переводы тех же предложений, сделанные людьми. А если помогает количество, то переводы учителя пригодятся вместе с человеческими, а от новых предложений толку будет ещё больше.

## 3. Ученик один, данные разные
{: id="3-same-student-different-data"}

Сравнивать можно только тех, кто начинал одинаково. Каждый ученик начинает как копия модели шестого урока. Число шагов, скорость обучения и тест у всех одни и те же.

У четверых различаются только данные. Пятый читает те же пары, что и первый, но учится на них по-другому, об этом будет раздел 4.

Один ученик нужен только для сравнения. Он получает одни переводы людей, которые и так уже прочитал раз двадцать. Если он станет лучше, то из-за лишних шагов. Остальным надо его обойти, иначе зачем всё это.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/ru/plan-light.png" width="760" alt="План урока. Пять учеников начинают как копии модели шестого урока и делают по 8000 шагов. Один снова читает переводы людей. Другой читает ещё и переводы учителя для тех же предложений. Третий получает к ним 1,63 миллиона новых предложений. Четвёртый получает то же самое без пар, где пропало предложение. Последний читает переводы людей и учится вероятностям трёх моделей курса. Тест у всех один" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/ru/plan-dark.png" width="760" alt="План урока. Пять учеников начинают как копии модели шестого урока и делают по 8000 шагов. Один снова читает переводы людей. Другой читает ещё и переводы учителя для тех же предложений. Третий получает к ним 1,63 миллиона новых предложений. Четвёртый получает то же самое без пар, где пропало предложение. Последний читает переводы людей и учится вероятностям трёх моделей курса. Тест у всех один" loading="lazy">

В таблицах ученики называются так:

- *people* читает только переводы людей;
- *people + teacher* читает ещё и переводы учителя для тех же предложений;
- *+ new sentences* получает к ним 1,63 миллиона новых;
- *+ new, checked* получает то же самое без пар, где пропало предложение;
- *soft targets* читает переводы людей и видит вероятности трёх моделей.

Батчи такие же, как на шестом уроке. Предложений два с половиной миллиона, так что токенизатору понадобится минута-другая:

```python
VOCAB_SIZE = tokenizer.get_vocab_size()
PAD = tokenizer.token_to_id("<pad>")
BOS = tokenizer.token_to_id("<bos>")
EOS = tokenizer.token_to_id("<eos>")
BATCH_TOKENS = 6_000
if SMOKE:
    BATCH_TOKENS = 600
    people, same, new = people.head(300), same.head(300), new.head(300)
    valid, test = valid.head(60), test.head(60)


def encode_pile(pile):
    pairs = []
    english = tokenizer.encode_batch(list(pile.en))
    russian = tokenizer.encode_batch(list(pile.ru))
    for en, ru in zip(english, russian):
        if len(en.ids) <= 64 and 0 < len(ru.ids) < 64:
            pairs.append((en.ids, ru.ids))
    return pairs


def make_batches(pairs):
    src, tgt = [pair[0] for pair in pairs], [pair[1] for pair in pairs]
    return training.make_batches(src, tgt, range(len(pairs)), BATCH_TOKENS,
                                 pad_id=PAD, bos_id=BOS, eos_id=EOS)


by_people = encode_pile(people)
same_whole = encode_pile(same[~lost_a_sentence(same)])
same_lost = encode_pile(same[lost_a_sentence(same)])
new_whole = encode_pile(new[~lost_a_sentence(new)])
new_lost = encode_pile(new[lost_a_sentence(new)])
by_teacher = same_whole + same_lost
valid_batches = make_batches(encode_pile(valid))
DATA = {
    "people": make_batches(by_people),
    "people + teacher": make_batches(by_people + by_teacher),
    "+ new sentences": make_batches(by_people + by_teacher + new_whole + new_lost),
    "+ new, checked": make_batches(by_people + same_whole + new_whole),
}
for name, batches in DATA.items():
    print(f"{name}: {len(batches):,} batches")
```

<pre class="tfs-printed" markdown="0"><code>people: 814 batches
people + teacher: 1,397 batches
+ new sentences: 4,710 batches
+ new, checked: 4,590 batches</code></pre>

Kaggle даёт две видеокарты, но пока не попросишь, ноутбук работает только на одной. Наш обучает по ученику на каждой. В Colab видеокарта одна, и те же задания выполнятся по очереди.

```python
if device == "cuda":
    GPUS = [f"cuda:{k}" for k in range(torch.cuda.device_count())]
else:
    GPUS = ["cpu"]
free_gpus = queue.Queue()
for gpu in GPUS:
    free_gpus.put(gpu)


def with_a_gpu(job):  # a job is a function of one argument, the GPU it may use
    gpu = free_gpus.get()
    try:
        return job(gpu)
    finally:
        free_gpus.put(gpu)


def run_all(jobs):
    with ThreadPoolExecutor(len(GPUS)) as pool:
        return list(pool.map(with_a_gpu, jobs))
```

Модели курса лежат на Hub, и рядом с каждой её конфигурация. Модель третьего урока старше, чем `tfs.modern`, поля `setup` у неё в файле нет, поэтому архитектуру 2017 года впишем сами:

```python
DESIGN_2017 = {"norm": "post", "ffn": "relu", "pos": "sinusoidal"}


def course_model(name, gpu):
    repo = f"xmarva/{name}"
    with open(hf_hub_download(repo, "config.json")) as f:
        config = json.load(f)
    config.setdefault("setup", DESIGN_2017)
    model = Seq2Seq(**config).to(gpu).eval()
    model.load_state_dict(load_file(hf_hub_download(repo, "model.safetensors"), device=gpu))
    return model
```

Первые двести шагов скорость обучения растёт, это знакомый вам разогрев. Модель ведь уже обучена, и слишком большой первый шаг её только испортит. Потом скорость равномерно убывает до нуля. Сам цикл обучения взят из третьего урока.

```python
START = "tfs-transformer-en-ru-tuned"  # lesson 6's model
STEPS = 8 if SMOKE else 8_000
WARMUP, PEAK = max(1, STEPS // 40), 1e-3
LOOKS = 2 if SMOKE else 8  # how often we stop and measure the validation loss


def learning_rate(step):
    if step < WARMUP:
        return PEAK * step / WARMUP
    return PEAK * (STEPS - step) / (STEPS - WARMUP)


histories, checkpoints = {}, {}


def train_student(name, batches, gpu, loss=None):
    start = time.perf_counter()
    student = course_model(START, gpu)
    optimizer, rng = training.adam(student), random.Random(SEED)
    history, last = [], []
    for look in range(LOOKS):
        training.train_steps(student, optimizer, batches, learning_rate, STEPS // LOOKS,
                             pad_id=PAD, first_step=look * (STEPS // LOOKS) + 1,
                             label_smoothing=0.09,  # lesson 6's value
                             device=gpu, loss=loss, rng=rng)
        measured = training.validation_loss(student, valid_batches, pad_id=PAD, device=gpu)
        history.append({"step": (look + 1) * (STEPS // LOOKS), "validation loss": measured})
        last.append({k: v.detach().cpu().clone() for k, v in student.state_dict().items()})
    histories[name] = history
    checkpoints[name] = last[-4:]  # the last four stops, for section 6
    print(f"{name}: {(time.perf_counter() - start) / 60:.0f} minutes")
    return student.eval()
```

## 4. Мягкие метки
{: id="4-soft-targets"}

До сих пор учитель сообщал ученику только предложение, которое написал бы сам. А знает он больше. На каждом месте у него есть вероятность для каждого токена словаря, а в готовое предложение попадает только самый вероятный.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/ru/targets-light.png" width="760" alt="Какое слово идёт после «Ты сделал это», четыре ответа. В переводе человека вся вероятность достаётся одному слову. Сглаживание меток забирает у него десятую часть и раздаёт всем токенам. Три модели дают слову «нарочно» 52 процента, слову «намеренно» 21, слову «специально» 20. При температуре 2 на эти три слова остаётся 6 процентов, а 94 достаются остальным 15 997 токенам" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/ru/targets-dark.png" width="760" alt="Какое слово идёт после «Ты сделал это», четыре ответа. В переводе человека вся вероятность достаётся одному слову. Сглаживание меток забирает у него десятую часть и раздаёт всем токенам. Три модели дают слову «нарочно» 52 процента, слову «намеренно» 21, слову «специально» 20. При температуре 2 на эти три слова остаётся 6 процентов, а 94 достаются остальным 15 997 токенам" loading="lazy">

В переводе человека стоит «нарочно», и все остальные слова считаются одинаково неправильными. На третьем уроке мы смягчили это сглаживанием меток. Оно забирает десятую часть вероятности и раздаёт всем поровну, так что «суп» получает столько же, сколько «намеренно».

Вероятности самой модели разумнее. По ним ученик видит, какие ошибки почти правильные.

Этот вид дистилляции появился раньше. Джеффри Хинтон, Ориол Виньялс и Джефф Дин описали его в 2015 году на примере фотографии BMW. Хорошая модель даёт небольшую вероятность тому, что это мусоровоз. Совсем небольшую, но всё-таки во много раз больше, чем тому, что это морковка<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Hinton, G., Vinyals, O., Dean, J. (2015). Distilling the Knowledge in a Neural Network. Мягкие метки и температура.">4</a>]</sup>.

Самое интересное тут как раз вероятности неправильных ответов. Все вероятности вместе называются **мягкими метками** (soft targets).

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/ru/two-ways-light.png" width="760" alt="Два способа дистиллировать переводчик. На уровне предложений учитель читает английский текст и пишет русское предложение целиком, а ученик учится на нём, как на переводе человека. На уровне слов оба читают одну и ту же пару, и на каждом месте ученик подгоняет свои вероятности под вероятности учителя для всех 16 000 токенов, поэтому словарь у них должен быть общий" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/ru/two-ways-dark.png" width="760" alt="Два способа дистиллировать переводчик. На уровне предложений учитель читает английский текст и пишет русское предложение целиком, а ученик учится на нём, как на переводе человека. На уровне слов оба читают одну и ту же пару, и на каждом месте ученик подгоняет свои вероятности под вероятности учителя для всех 16 000 токенов, поэтому словарь у них должен быть общий" loading="lazy">

В машинном переводе у этих двух видов есть свои названия. Когда ученик учится на готовых предложениях учителя, это **дистилляция на уровне предложений** (sequence-level). Когда на его вероятностях, это **дистилляция на уровне слов** (word-level).

Для второй нужно, чтобы токены у учителя и ученика были одни и те же. А opus-mt режет русский текст по-своему, у него в словаре 62 518 токенов, у нас 16 000. Так что его вероятности нам не пригодятся.

Зато у нас есть три модели с нашими токенами, из третьего, пятого и шестого уроков. Вместе они переводят лучше, чем любая из них отдельно, это мы проверим в разделе 6. Вот они и будут учителем.

**Потеря.** Учитель ставит каждому токену $$k$$ из словаря $$V$$ оценку $$z^*_k$$, ученик ставит свою, $$z_k$$. Обе превращаются в вероятности через softmax, но сначала их делят на одну и ту же **температуру** $$T$$:

$$q_k = \frac{\exp(z^*_k / T)}{\sum_{j \in V} \exp(z^*_j / T)}$$

$$p_k = \frac{\exp(z_k / T)}{\sum_{j \in V} \exp(z_j / T)}$$

При $$T = 1$$ это обычные вероятности. Если температура выше, разница между ними меньше, и маленькие начинают что-то значить. Ученика обучают на перекрёстной энтропии между теми и другими:

$$\mathcal{L} = -T^2 \sum_{k \in V} q_k \log p_k$$

Для перевода человека $$q$$ равно единице у правильного токена и нулю у остальных. От суммы остаётся одно слагаемое, и это та самая перекрёстная энтропия, которой мы пользуемся с третьего урока. Множитель $$T^2$$ нужен из-за градиентов: когда оценки делят на $$T$$, градиенты уменьшаются примерно в $$T^2$$ раз. У Хинтона была ещё и вторая потеря, на правильных ответах, и он хотел, чтобы их соотношение не зависело от температуры. У нас потеря одна, и множитель мало что меняет. А вот добавите вторую, и он понадобится.

Проверим это на пяти выдуманных оценках. Учитель уверен в ответе так же, как человек, и должна получиться обычная перекрёстная энтропия:

```python
def soft_cross_entropy(z_student, z_teacher, T):
    q = (z_teacher / T).softmax(dim=-1)
    log_p = (z_student / T).log_softmax(dim=-1)
    return -(q * log_p).sum(dim=-1) * T * T


z_student = torch.tensor([1.0, 2.0, 0.5, 0.3, 0.0])
certain = torch.tensor([100.0, 0.0, 0.0, 0.0, 0.0])
ordinary = F.cross_entropy(z_student[None], torch.tensor([0]))
print("the ordinary cross-entropy:", round(ordinary.item(), 4))
ours = soft_cross_entropy(z_student, certain, T=1)
print("with the certain teacher:  ", round(ours.item(), 4))
assert torch.isclose(ours, ordinary)
```

<pre class="tfs-printed" markdown="0"><code>the ordinary cross-entropy: 1.6466
with the certain teacher:   1.6466</code></pre>

А теперь настоящий учитель. Три модели переводят вместе, на каждом шаге их вероятности усредняются. Снаружи этот класс выглядит как одна модель, поэтому и декодирование третьего урока, и наша новая потеря работают с ним как есть:

```python
class Ensemble(nn.Module):
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def encode(self, src):  # the three memories side by side in one tensor
        return torch.cat([model.encode(src) for model in self.models], dim=-1)

    def decode(self, tgt, memory, src):
        total = 0
        for model, part in zip(self.models, memory.chunk(len(self.models), dim=-1)):
            total = total + model.decode(tgt, part, src).float().softmax(dim=-1)
        # logarithms of probabilities can stand in for scores: a softmax turns them back
        return (total / len(self.models)).clamp_min(1e-9).log()

    def forward(self, src, tgt):
        return self.decode(tgt, self.encode(src), src)


COURSE = ["tfs-transformer-en-ru",  # lesson 3
          "tfs-transformer-en-ru-llama",  # lesson 5
          "tfs-transformer-en-ru-tuned"]  # lesson 6


def three_models(gpu):
    return Ensemble([course_model(name, gpu) for name in COURSE]).eval()


together = three_models(GPUS[0])
src = torch.tensor([tokenizer.encode(SENTENCE).ids], device=GPUS[0])
tgt = torch.tensor([[BOS] + tokenizer.encode("Ты сделал это").ids], device=GPUS[0])
with torch.no_grad():
    z = together(src, tgt)[0, -1]  # what comes after «Ты сделал это»
best = z.topk(3).indices
rows = {"next token": [tokenizer.decode([i]) for i in best.tolist()] + ["all the others"]}
for T in [1, 2, 4]:
    q = (z / T).softmax(dim=-1)
    rows[f"T = {T}"] = q[best].tolist() + [1 - q[best].sum().item()]
table(pd.DataFrame(rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">next token</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">T = 1</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">T = 2</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">T = 4</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">нарочно</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.521</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.026</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.001</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">намер</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.209</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.016</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.001</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">специально</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.197</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.016</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.001</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all the others</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.073</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.942</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.996</td></tr></tbody></table></div>

При $$T = 1$$ читать учителя одно удовольствие. Три способа сказать *on purpose*, первым самый вероятный, и семь процентов на весь остальной русский язык. (Один из них пока только «намер», это первый токен слова «намеренно».) Из одного перевода ученик бы этого не узнал.

А при $$T = 2$$ всё пропало. Девяносто четыре процента вероятности ушло токенам, которым здесь делать нечего. Каждому досталось почти ничего, но их же шестнадцать тысяч. Да и учились наши модели со сглаживанием меток, поэтому совсем нулевой вероятности не дают никому.

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Осторожно</p>

Температура из чужой статьи может всё испортить. У Хинтона ученик на MNIST учился при $$T = 20$$, но там он выбирал из десяти цифр. У его модели для распознавания речи было 14 000 выходов, и лучше всего подошла $$T = 2$$. Прежде чем брать чужую температуру, посмотрите, куда уходит вероятность.
</div>

Так что остаёмся при $$T = 1$$. Ким и Раш попробовали 1; 1,5 и 2 и пришли к тому же.

Стоит ли вообще учить будущего учителя со сглаживанием меток? Все три наших так и обучены. Рафаэль Мюллер, Саймон Корнблит и Джеффри Хинтон обнаружили, что такие учителя учат хуже. Сглаживание стирает как раз те мелкие различия между неправильными ответами, на которых ученик мог бы учиться<sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Müller, R., Kornblith, S., Hinton, G. (2019). When Does Label Smoothing Help? NeurIPS. И когда сглаживание меток мешает дистилляции.">5</a>]</sup>.

Правда, проверяли они на картинках. Через два года другая группа проверила и на переводе, и никакого вреда не нашла<sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Shen, Z., Liu, Z., Xu, D., Chen, Z., Cheng, K.-T., Savvides, M. (2021). Is Label Smoothing Truly Incompatible with Knowledge Distillation: An Empirical Study. ICLR.">6</a>]</sup>. Если будете обучать модель специально для дистилляции, попробуйте и так и так.

## 5. Обучаем пятерых учеников
{: id="5-training-the-five-students"}

Четверо учатся на предложениях, это `train_student` уже умеет. Пятому нужна своя потеря, та самая формула, усреднённая по всем токенам, кроме заполнителя:

```python
def learn_from_sentences(name):
    return lambda gpu: train_student(name, DATA[name], gpu)


def learn_from_probabilities(gpu):
    teachers = three_models(gpu)

    def loss(student, batch):
        src, tgt_in, tgt_out = [t.to(gpu) for t in batch]
        z_student = student(src, tgt_in).float()
        with torch.no_grad():
            z_teachers = teachers(src, tgt_in)
        real = tgt_out != PAD
        return soft_cross_entropy(z_student[real], z_teachers[real], T=1).mean()

    return train_student("soft targets", DATA["people"], gpu, loss)


start = time.perf_counter()
NAMES = ["people", "people + teacher", "+ new sentences", "+ new, checked"]
# the longest job goes first, so that no GPU stands idle at the end
jobs = [learn_from_probabilities] + [learn_from_sentences(name) for name in NAMES]
students = dict(zip(["soft targets", *NAMES], run_all(jobs)))
print(f"{len(jobs)} students in {(time.perf_counter() - start) / 60:.0f} minutes")
```

<pre class="tfs-printed" markdown="0"><code>people: 11 minutes
people + teacher: 12 minutes
soft targets: 27 minutes
+ new sentences: 11 minutes
+ new, checked: 11 minutes
5 students in 38 minutes</code></pre>

```python
STYLE = {"people": COLORS["data"], "people + teacher": COLORS["enc"],
         "+ new sentences": COLORS["muted"], "+ new, checked": COLORS["dec"],
         "soft targets": COLORS["att"]}
fig, ax = plt.subplots(figsize=(8, 3.4))
for name, history in histories.items():
    curve = pd.DataFrame(history)
    ax.plot(curve.step, curve["validation loss"], marker="o", ms=4,
            color=STYLE[name], label=name)
ax.set_xlabel("training step")
ax.set_ylabel("validation loss")
ax.set_title("Loss on pairs translated by people")
ax.legend()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/10/ru/output-01.png" alt="Потеря пяти учеников на парах, которые перевели люди. У ученика с мягкими метками она самая низкая с первой проверки до последней, а у двух учеников с новыми предложениями самая высокая" loading="lazy">

Потеря здесь посчитана на переводах людей, и лучше всех выглядит ученик с мягкими метками. А на 1,63 миллиона новых предложений мы как будто зря потратили время видеокарты. Если бы у меня была только эта картинка, я бы опубликовала ученика трёх моделей, а про остальных забыла.

Ну а теперь пусть они переведут тест.

```python
comet = Comet(GPUS[0])
sentences = list(dict.fromkeys(test.en))
outputs, scores = {}, {}


def score(name, translations):
    outputs[name] = dict(zip(sentences, translations))
    written = test.en.map(outputs[name])
    test[f"COMET {name}"] = comet.score(test.en, written, test.ru)
    scores[name] = {"COMET": test[f"COMET {name}"].mean(),
                    "BLEU": sacrebleu.corpus_bleu(list(written), [list(test.ru)]).score,
                    "chrF": sacrebleu.corpus_chrf(list(written), [list(test.ru)]).score}


def translate_with(model):
    return lambda gpu: decoding.beam_search(model.to(gpu), tokenizer, sentences)


contestants = {"lesson 6": course_model(START, GPUS[0]), **students}
jobs = [translate_with(model) for model in contestants.values()]
for name, translations in zip(contestants, run_all(jobs)):
    score(name, translations)
results = pd.DataFrame(scores).T.rename_axis("student").reset_index()
table(results, digits=4)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">student</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8847</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.1760</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.3722</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">soft targets</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8919</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.2219</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.2990</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8915</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.3883</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.2753</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people + teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8979</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.0502</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.3731</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ new sentences</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9072</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41.8719</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.3314</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ new, checked</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9078</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.4864</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.8968</td></tr></tbody></table></div>

У COMET порядок совсем другой. Ученик с самой низкой потерей почти ничего не выиграл у того, который просто дальше читал переводы людей.

Переводы учителя для уже знакомых предложений кое-что дали. А новые предложения, от которых по потере никакого толку не было, дали больше всего, +0,023 к модели шестого урока. Там за целый час подбора мы получили +0,002.

Между *people* и *+ new sentences* разница 0,016. Это много? Том Коцми с соавторами взяли тысячи пар переводящих моделей и сравнили COMET с оценками людей.

Когда две модели различались на 0,0094, люди соглашались с COMET примерно в 90% случаев<sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: Kocmi, T., Zouhar, V., Federmann, C., Post, M. (2024). Navigating the Metrics Maze: Reconciling Score Magnitudes and Accuracies. ACL.">7</a>]</sup>.

Потеря ошиблась вот почему. Она показывает, насколько хорошо ученик предсказывает то, что написал *человек*. А ученик с новыми предложениями научился писать как opus-mt.

Человек написал «вы», ученик ждёт «ты», и потеря растёт, хотя перевод правильный. С BLEU та же история, она считает общие слова с переводом одного-единственного человека. Так что и по ней наш лучший ученик далеко не первый.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Не выбирайте дистиллированного ученика по потере на переводах людей. Вы же сами научили его писать по-другому.
</div>

Вернёмся к вопросу из раздела 2. Помогли и новые переводы старых предложений, и совсем новые предложения, причём вторые сильнее. Похоже, у нас правы Гордон и Ду, и польза от учителя в том, что данных становится больше.

Осталось узнать, помогает ли простота сама по себе. Для этого нужен ученик, который читает только учителя. Он будет в следующем разделе.

### Чего не видно по среднему
{: id="what-the-average-doesnt-show"}

Двое лучших почти сравнялись. Один из них не видел 31 тысячу пар, где предложений стало меньше. Посчитаем предложения так же, как в разделе 1, только теперь в переводах теста:

```python
opus = from_hub("xmarva/tfs-translations-en-ru", "test")  # lesson 4 translated the test set
by_opus = dict(zip(opus.en, opus["opus-mt-en-ru"]))
two_or_more = count_sentences(test.en) > 1
written = {"people": test.ru, "the teacher": test.en.map(by_opus),
           "lesson 6's model": test.en.map(outputs["lesson 6"])}
for name in ["people", "+ new sentences", "+ new, checked"]:
    written[f"student: {name}"] = test.en.map(outputs[name])
rows = []
for name, translations in written.items():
    fewer = count_sentences(translations) < count_sentences(test.en)
    rows.append({"translator": name, "fewer sentences": fewer[two_or_more].mean()})
print(f"pairs with two English sentences or more: {two_or_more.sum():,} of {len(test):,}")
display(table(pd.DataFrame(rows), digits=2))

TWO = ["Who are you? What do you want?", "Can you believe it? We're in Germany!",
       "I don't have much. How about you?"]
rows = {"English": TWO}
for name in ["+ new sentences", "+ new, checked"]:
    rows[name] = decoding.beam_search(students[name], tokenizer, TWO)
table(pd.DataFrame(rows))
```

<pre class="tfs-printed" markdown="0"><code>pairs with two English sentences or more: 1,146 of 36,385</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">translator</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">fewer sentences</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.11</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.64</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6&#x27;s model</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.20</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">student: people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.15</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">student: + new sentences</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.72</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">student: + new, checked</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.11</td></tr></tbody></table></div>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">+ new sentences</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">+ new, checked</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Who are you? What do you want?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Кто ты такой?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Кто ты такой? Чего ты хочешь?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Can you believe it? We&#x27;re in Germany!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Можешь в это поверить?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Ты можешь в это поверить? Мы в Германии!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I don&#x27;t have much. How about you?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У меня мало.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">У меня мало. Как насчет тебя?</td></tr></tbody></table></div>

У модели шестого урока предложений становилось меньше в одном случае из пяти. Ученик прочитал два миллиона пар учителя, и теперь это семь случаев из десяти, даже чуть чаще, чем у самого учителя. А у того, кто учился на проверенных данных, это бывает так же редко, как у людей.

Дайте ученику *+ new sentences* два вопроса подряд, *Who are you? What do you want?* Первый он переведёт, а про второй забудет.

Одной пары из шестидесяти ему хватило. В большинстве пар предложение одно, и что делать со вторым, по ним не узнаешь.

А там, где предложений хотя бы два, в двух случаях из трёх их стало меньше. Где-то их соединила безобидная запятая, где-то одно пропало, и ученик эти случаи не различает. Исправить это удалось одним регулярным выражением.

COMET по всему тесту почти ничего не заметила. На Tatoeba редко пишут по два предложения подряд. Зато в письмах и сообщениях постоянно.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Ошибка может быть редкой во всех данных и при этом обычной для какого-то одного вида предложений. Чтобы её выучить, этого достаточно. Поэтому считайте ошибки отдельно для каждого вида предложений: до обучения в данных, после обучения в переводах.
</div>

Дальше «наш ученик» — это тот, который учился на проверенных данных.

```python
BEST = "+ new, checked"
```

## 6. Остальное из списка
{: id="6-the-rest-of-the-list"}

Осталось то, для чего учитель не нужен. Ансамбль и усреднение чекпоинтов легко спутать с дистилляцией, там тоже несколько наборов весов:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/ru/together-light.png" width="760" alt="Три способа использовать несколько моделей. Ансамбль запускает все три и усредняет их вероятности, это втрое дороже. При усреднении чекпоинтов берут несколько чекпоинтов одного обучения и получают одну модель, которая стоит как одна. При дистилляции три модели работают только во время обучения, и остаётся один ученик" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/ru/together-dark.png" width="760" alt="Три способа использовать несколько моделей. Ансамбль запускает все три и усредняет их вероятности, это втрое дороже. При усреднении чекпоинтов берут несколько чекпоинтов одного обучения и получают одну модель, которая стоит как одна. При дистилляции три модели работают только во время обучения, и остаётся один ученик" loading="lazy">

**Ансамбль** — это несколько моделей, которые переводят вместе. Один у нас уже есть, те три модели, которые учили *soft targets*.

**Усреднение чекпоинтов** дешевле. Берём несколько последних, усредняем каждое число и получаем одну модель. Переводит она с той же скоростью, что и обычная. В статье 2017 года так сделали с пятью последними чекпоинтами базовой модели<sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Vaswani, A., et al. (2017). Attention Is All You Need. NeurIPS.">8</a>]</sup>.

Мартин Попел и Ондржей Бояр измерили, сколько это даёт. Обычно около 0,2 BLEU за пять минут работы<sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Источник 9: Popel, M., Bojar, O. (2018). Training Tips for the Transformer Model. Сколько даёт усреднение чекпоинтов.">9</a>]</sup>. Мы усредним последние четыре чекпоинта *people*. Этот ученик просто учился дальше на тех же данных, и будет видно, что дало само усреднение.

```python
def average(states):
    mean = {}
    for key in states[0]:
        mean[key] = sum(state[key].float() for state in states) / len(states)
    return mean


averaged = course_model(START, GPUS[0])
averaged.load_state_dict(average(checkpoints["people"]))
jobs = [translate_with(three_models(GPUS[0])), translate_with(averaged)]
for name, translations in zip(["three models together", "people, averaged"], run_all(jobs)):
    score(name, translations)
compared = ["lesson 6", "three models together", "soft targets",
            "people", "people, averaged"]
results = pd.DataFrame(scores).T.loc[compared].rename_axis("translator").reset_index()
table(results, digits=4)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">translator</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8847</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.1760</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.3722</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">three models together</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8953</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.8020</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.7123</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">soft targets</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8919</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.2219</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.2990</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8915</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.3883</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.2753</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people, averaged</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8914</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.3149</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.2172</td></tr></tbody></table></div>

Втроём модели переводят лучше, чем модель шестого урока, а она из них самая сильная. И BLEU у них лучшая из всех, кого мы обучили. Но и работы на каждое предложение втрое больше.

А вот их ученику, *soft targets*, похвастаться почти нечем. Он обошёл того, кто просто дальше читал переводы людей, на 0,0004.

Усреднение нам ничего не дало. Скорость обучения у нас к концу падает до нуля, поэтому последние четыре чекпоинта — почти одна и та же модель. Усреднять-то и нечего.

В таблице ниже есть модель, которой это помогло. У неё осталось расписание шестого урока, оно до нуля не доходит, и усреднение последних пяти чекпоинтов прибавило 0,004.

**Учить дольше и взять ученика побольше** за время этого ноутбука не успеть. Я сделала это заранее, а заодно обучила несколько моделей с нуля на каждой части данных. Их оценки на том же тесте лежат на Hub рядом с данными:

```python
long_runs = from_hub(TEACHER_DATA, "long_runs")
table(long_runs, digits=4)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">run</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">data</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">started from</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">million weights</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">steps</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">validation loss</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scratch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.6000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,280</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9785</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.3982</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.6105</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8869</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">teacher only</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scratch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.6000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,280</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.6021</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">38.2387</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.1498</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8861</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people, 5 stops averaged</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scratch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.6000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,280</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9439</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.2807</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.2679</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8913</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people + teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people + teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scratch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.6000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,280</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9718</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.0612</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.4553</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8962</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">teacher only, with the new</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">teacher + new</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scratch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.6000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,280</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.3199</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41.0047</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.1999</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9090</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">twice the steps</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ new, checked</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.6000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9465</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.2138</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">62.7320</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9135</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">22.7M weights</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ new, checked</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scratch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22.7000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9548</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.3227</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">63.0387</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9179</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">soft targets, T = 2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.6000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.0400</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40.2044</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">58.3193</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8740</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">52.3M weights</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">teacher + new</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">scratch</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">52.3000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32,560</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.9365</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26.9697</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">46.2672</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8040</td></tr></tbody></table></div>

Начнём с первых двух строк, в них ответ на вопрос из раздела 2. Одна модель училась на переводах людей, другая на переводах учителя для тех же предложений, по одному на каждое.

Данные проще, шагов столько же, COMET та же. Значит, простота сама по себе здесь ничего не дала.

Модель из пятой строки вообще не видела человеческих переводов. И двух миллионов переводов учителя ей хватило, чтобы обойти все строки выше.

Шестая и седьмая строки — это остаток нашего списка, обе модели учились на проверенных данных. Вдвое больше шагов дали нашему ученику ещё 0,006.

Модель с 22,7 миллиона весов обучалась с нуля, сделала 10 000 шагов и дошла до 0,918. Это лучший результат из всего, что я обучила. Эти две модели я тоже проверила, предложения они теряют не чаще, чем люди.

Последние две строки — неудачи, и оставила я их нарочно. Одна из-за температуры из раздела 4. Ученик, которого учили при $$T = 2$$, стал хуже, чем был до урока.

У другой 52 миллиона весов, а скорость обучения осталась с шестого урока, где её подобрали для модели впятеро меньше. Потеря взлетела, и всё. Меняете размер модели, подбирайте скорость заново.

## 7. Рядом с большими моделями
{: id="7-next-to-the-big-ones"}

Теперь сравним ученика с другими. С учителем, конечно. Ещё с NLLB, это переводчик от Meta на двести языков. Самая маленькая его версия тоже ученик, её дистиллировали из модели с 54,5 миллиарда весов<sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Источник 10: NLLB Team (2022). No Language Left Behind.">10</a>]</sup>.

И с Qwen2.5. Это обычные языковые модели, переводить их специально не учили, но если попросить, переводят. Все получают одни и те же две тысячи английских предложений:

```python
picked = random.Random(42).sample(sentences, min(2_000, len(sentences)))
part = test[test.en.isin(picked)].copy()
part_scores = []


def score_part(name, translations):
    written = list(part.en.map(translations))
    marks = comet.score(part.en, written, part.ru)
    part_scores.append({"translator": name, "COMET": sum(marks) / len(marks),
                        "BLEU": sacrebleu.corpus_bleu(written, [list(part.ru)]).score,
                        "chrF": sacrebleu.corpus_chrf(written, [list(part.ru)]).score})


@torch.no_grad()
def ask_nllb(texts, batch_size=64):
    name = "facebook/nllb-200-distilled-600M"
    words = AutoTokenizer.from_pretrained(name, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(name, dtype=torch.float16)
    model = model.to(GPUS[0]).eval()
    russian = words.convert_tokens_to_ids("rus_Cyrl")
    written = {}
    order = sorted(texts, key=len)
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        batch = words(chunk, return_tensors="pt", padding=True).to(GPUS[0])
        output = model.generate(**batch, forced_bos_token_id=russian, num_beams=4,
                                max_new_tokens=128)
        answers = words.batch_decode(output, skip_special_tokens=True)
        for text, translation in zip(chunk, answers):
            written[text] = normalize(translation)
    return written


@torch.no_grad()
def ask_qwen(texts, batch_size=32):
    name = "Qwen/Qwen2.5-1.5B-Instruct"
    words = AutoTokenizer.from_pretrained(name, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16)
    model = model.to(GPUS[0]).eval()
    system = "You are a professional translator from English into Russian."
    request = "Translate this sentence into Russian. Reply with the translation only.\n\n"
    written = {}
    order = sorted(texts, key=len)
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        chats = [[{"role": "system", "content": system},
                  {"role": "user", "content": request + text}] for text in chunk]
        prompts = words.apply_chat_template(chats, tokenize=False,
                                            add_generation_prompt=True)
        batch = words(prompts, return_tensors="pt", padding=True).to(GPUS[0])
        output = model.generate(**batch, max_new_tokens=96, do_sample=False)
        answers = words.batch_decode(output[:, batch["input_ids"].shape[1]:],
                                     skip_special_tokens=True)
        for text, answer in zip(chunk, answers):
            lines = answer.strip().splitlines() or [""]
            written[text] = normalize(lines[0])
    return written
```

```python
if not SMOKE:  # several gigabytes each, so CI leaves them out
    score_part("NLLB, 600M", ask_nllb(picked))
    torch.cuda.empty_cache()
    score_part("Qwen2.5, 1.5B", ask_qwen(picked))
    torch.cuda.empty_cache()
score_part("opus-mt, the teacher", by_opus)
score_part("lesson 6's model", outputs["lesson 6"])
score_part("our student", outputs[BEST])
table(pd.DataFrame(part_scores), digits=4)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">translator</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BLEU</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">chrF</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">NLLB, 600M</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9278</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">41.9791</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">62.6093</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Qwen2.5, 1.5B</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8601</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">23.8990</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">46.6605</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">opus-mt, the teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9297</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.0575</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64.2004</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6&#x27;s model</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8896</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.4609</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60.8395</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">our student</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9076</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">42.1430</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">61.5794</td></tr></tbody></table></div>

Учитель пока впереди ученика, NLLB почти наравне с учителем. А наши 9,6 миллиона весов обошли языковую модель, у которой их больше в сто шестьдесят раз.

Приятно, но больших выводов не делайте. Предложения на Tatoeba короткие и простые. Наш ученик прочитал таких два с половиной миллиона и больше не читал ничего.

Дайте ученику и Qwen договор или стихи, и всё будет по-другому. Да и у учителя тут преимущество, на Tatoeba его проверяли ещё во время обучения.

Но качество — это только половина дела. Маленькие модели вообще-то нужны ради скорости:

```python
def milliseconds(translate, texts):
    start = time.perf_counter()
    for text in texts:
        translate(text)  # one at a time, as a person types them
    return round(1000 * (time.perf_counter() - start) / len(texts))


few = random.Random(SEED).sample(sentences, 3 if SMOKE else 60)
small = students[BEST].cpu()
big = AutoModelForSeq2SeqLM.from_pretrained(TEACHER).eval()


def small_greedy(text):
    return decoding.greedy(small, tokenizer, [text])


def small_beam(text):
    return decoding.beam_search(small, tokenizer, [text])


def big_greedy(text):
    return big.generate(**teacher_tokenizer([text], return_tensors="pt"), max_new_tokens=60,
                        num_beams=1)


def big_beam(text):
    return big.generate(**teacher_tokenizer([text], return_tensors="pt"), max_new_tokens=60,
                        num_beams=4)


rows = [{"decoding": "greedy", "student, ms": milliseconds(small_greedy, few),
         "teacher, ms": milliseconds(big_greedy, few)},
        {"decoding": "beam of 4", "student, ms": milliseconds(small_beam, few),
         "teacher, ms": milliseconds(big_beam, few)}]
print("milliseconds per sentence on a CPU, without a cache in the student's decoder")
display(table(pd.DataFrame(rows)))
small = small.to(GPUS[0])
```

<pre class="tfs-printed" markdown="0"><code>milliseconds per sentence on a CPU, without a cache in the student&#x27;s decoder</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">decoding</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">student, ms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">teacher, ms</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">greedy</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">77</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">208</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">beam of 4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">131</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">398</td></tr></tbody></table></div>

На обычном процессоре ученик раза в три быстрее учителя. И это притом, что его декодер ради каждого токена пересчитывает всё предложение. С кэшем из пятого урока разница была бы ещё больше.

Жадное декодирование занимает чуть больше половины времени лучевого поиска, а ученик Кима и Раша ничего на нём не терял. А наш?

```python
rows = []
for name in ["lesson 6", BEST]:
    model = contestants[name].to(GPUS[0])
    greedy = decoding.greedy(model, tokenizer, sentences)
    marks = comet.score(test.en, test.en.map(dict(zip(sentences, greedy))), test.ru)
    rows.append({"model": name, "COMET, greedy": sum(marks) / len(marks),
                 "COMET, beam of 4": scores[name]["COMET"]})
table(pd.DataFrame(rows), digits=4)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET, greedy</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">COMET, beam of 4</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8721</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.8847</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">+ new, checked</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9027</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.9078</td></tr></tbody></table></div>

Наш кое-что теряет, но меньше половины того, что теряла модель шестого урока. Для большинства предложений он выучил один перевод и увереннее знает, какое слово следующее, поэтому лучевой поиск помогает ему меньше.

## 8. Чему ещё научился ученик
{: id="8-what-else-the-student-learned"}

По среднему не видно, где именно стало лучше. Поэтому сначала оценки для предложений разной длины:

```python
words = test.en.str.split().str.len()
labels = ["1–4", "5–7", "8–10", "11–15", "over 15"]
bins = pd.cut(words, [0, 4, 7, 10, 15, 100], labels=labels)
by_length = test.groupby(bins, observed=True).agg(
    pairs=("en", "size"),
    before=("COMET lesson 6", "mean"),
    after=(f"COMET {BEST}", "mean"),
)
by_length["gain"] = by_length.after - by_length.before
table(by_length.rename_axis("words").reset_index(), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">words</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">pairs</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">before</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">after</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">gain</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">1–4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7,332</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.901</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.915</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.014</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">5–7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19,067</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.909</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.924</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.016</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">8–10</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7,155</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.874</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.903</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.029</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">11–15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,024</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.775</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.840</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.064</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">over 15</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">805</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.544</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.675</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.131</td></tr></tbody></table></div>

```python
fig, ax = plt.subplots(figsize=(8, 3))
x = np.arange(len(by_length))
ax.bar(x - 0.2, by_length.before, 0.38, color=COLORS["muted"], label="before")
ax.bar(x + 0.2, by_length.after, 0.38, color=COLORS["dec"], label="after")
ax.set_xticks(x, by_length.index)
ax.set_ylim(0.4, 1)
ax.set_xlabel("words in the English sentence")
ax.set_ylabel("COMET")
ax.set_title("The longer the sentence, the more the new data help")
ax.legend()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/10/ru/output-02.png" alt="COMET для предложений разной длины, до и после. До семи слов столбики почти одинаковые, а после пятнадцати ученик далеко впереди" loading="lazy">

Короткие прибавили немного, там и улучшать-то было почти нечего. А длинные модель шестого урока переводила плохо, и ученик подтянулся в основном как раз на них. Неудивительно, если посмотреть, что в каких данных лежит:

```python
rows = []
for name, pile in [("people", people), ("new sentences", new)]:
    long_pairs = pile.en.str.split().str.len() > 15
    rows.append({"pile": name, "pairs over 15 words": long_pairs.sum(),
                 "share": long_pairs.mean()})
table(pd.DataFrame(rows), digits=3)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">pile</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">pairs over 15 words</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">share</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,538</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.009</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">new sentences</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64,128</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.039</td></tr></tbody></table></div>

Люди на Tatoeba предпочитают короткие предложения, и их можно понять. Учитель переводил всё, что дали, и длинных примеров у него вышло в четырнадцать раз больше. Вот три длинных предложения из теста, у которых оценка выросла сильнее всего:

```python
test["gain"] = test[f"COMET {BEST}"] - test["COMET lesson 6"]
better = test.sort_values("gain", ascending=False).drop_duplicates("en")
long_ones = better[better.en.str.split().str.len() > 12].head(3)
rows = []
for en in long_ones.en:
    rows.append({"English": en, "before": outputs["lesson 6"][en],
                 "after": outputs[BEST][en]})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">before</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">after</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The notion of algorithm forms the core of all of the computation theory.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Исследование экспортированных бланк.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Определение алгоритма формирует центр всей теории вычисления.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Although Tom pretends not to be interested in Maria, he is actually strongly attached to her.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хотя Том притворяется, что Мария, он, вообще-то, сильна к ней.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хотя Том притворяется, что его не интересует Мария, он на самом деле сильно привязан к ней.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom was holding a bloody knife in his hand when the police entered the room.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том держал в руке крови в своей руке до крови.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том держал в руке кровавый нож, когда полиция вошла в комнату.</td></tr></tbody></table></div>

Средний столбец прекрасен. В первой строке модель шестого урока пишет про «исследование экспортированных бланк», а алгоритма там и в помине нет.

В третьей Том держит «в руке крови в своей руке до крови». А справа все три раза написано то же, что и по-английски.

Вернёмся к Тому, которому нездоровится, и к королеве. Переводы взяты из моего запуска. На другой видеокарте ошибки могут быть другими.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/ru/mistake-light.png" width="760" alt="Как ошибка учителя попадает к ученику. В парах, которые перевели люди, выражение «under the weather» встречается 12 раз, и ни один из 12 переводов не буквальный. Учитель перевёл 33 таких предложения, и 22 из них буквально. Модель шестого урока училась у людей и пишет «Тому немного нездоровится». Ученик учился и у людей, и у учителя и пишет «Том немного под погодой»" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/ru/mistake-dark.png" width="760" alt="Как ошибка учителя попадает к ученику. В парах, которые перевели люди, выражение «under the weather» встречается 12 раз, и ни один из 12 переводов не буквальный. Учитель перевёл 33 таких предложения, и 22 из них буквально. Модель шестого урока училась у людей и пишет «Тому немного нездоровится». Ученик учился и у людей, и у учителя и пишет «Том немного под погодой»" loading="lazy">

```python
TOM = ["Tom is a bit under the weather.", "I'm not going to beat around the bush.",
       "Queen Elizabeth I passed away in 1603.", "Carrots are good for the eyesight."]
before = decoding.beam_search(contestants["lesson 6"], tokenizer, TOM)
after = decoding.beam_search(students[BEST], tokenizer, TOM)
table(pd.DataFrame({"English": TOM, "before": before, "after": after}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">before</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">after</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom is a bit under the weather.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Тому немного нездоровится.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том немного под погодой.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I&#x27;m not going to beat around the bush.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я не собираюсь ходить вокруг да около.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я не собираюсь бить по кустам.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Queen Elizabeth I passed away in 1603.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Королева Елизавета I умерла в 1603 году.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Королева Елизавета, которая я умерла в 1603 году.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Carrots are good for the eyesight.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Морковь полезна для землетрясения.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мореоты хороши для здравоохранения.</td></tr></tbody></table></div>

Модель шестого урока эту идиому знала. Она училась у людей, а у людей Тому нездоровится. Наш ученик прочитал больше пар учителя, чем человеческих, и теперь Том у него под погодой.

*Beat around the bush* значит ходить вокруг да около, а ученик теперь бьёт по кустам. Королеве модель шестого урока оставила её номер. Ученик, как и учитель, сделал из номера местоимение, и предложение развалилось: «Королева Елизавета, которая я умерла в 1603 году».

А морковь? Для землетрясения она больше не полезна. Теперь она хороша для здравоохранения, правда, называется почему-то «мореоты».

Модель с 22,7 миллиона весов справилась: «Морковь хороша для зрения».

И ещё одна привычка, её уже можно посчитать. В разделе 2 учитель тыкал почти всем. А как часто это делают остальные?

```python
both = pd.concat([same.ru, new.ru])
rows = [{"who": "people, test set", "«ты»": friendly(test.ru)},
        {"who": "the teacher", "«ты»": friendly(both)},
        {"who": "lesson 6's model", "«ты»": friendly(outputs["lesson 6"].values())},
        {"who": "our student", "«ты»": friendly(outputs[BEST].values())}]
table(pd.DataFrame(rows), digits=2)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">who</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">«ты»</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">people, test set</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">the teacher</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.81</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">lesson 6&#x27;s model</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.80</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">our student</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.92</td></tr></tbody></table></div>

Виноват тут не один учитель. Наша модель говорила «ты» в четырёх случаях из пяти ещё до знакомства с ним.

Кто всегда пишет самый вероятный перевод, тот и местоимение ставит самое вероятное. С учителем стало только хуже. И если переводы читают ваши клиенты, они это заметят раньше, чем COMET.

## 9. С чего начать со своей моделью
{: id="9-what-to-try-first-on-your-own-model"}

Всё, что мы попробовали, на одной картинке:

```python
bars = {name: scores[name]["COMET"] for name in scores}
if not SMOKE:
    longer = long_runs.set_index("run").COMET
    for name in ["twice the steps", "22.7M weights", "soft targets, T = 2"]:
        bars[name] = longer[name]
bars = pd.Series(bars).sort_values()
start_score = scores["lesson 6"]["COMET"]
fig, ax = plt.subplots(figsize=(8, 0.42 * len(bars) + 1))
colors = [COLORS["dec"] if value > start_score else COLORS["muted"] for value in bars]
drawn = ax.barh(bars.index, bars - start_score, color=colors)
ax.bar_label(drawn, fmt="%+.3f", padding=4)
ax.margins(x=0.12)
ax.axvline(0, color=COLORS["ink"], lw=1)
ax.set_xlabel("COMET compared with lesson 6's model")
ax.set_title("What each item on the list was worth")
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/10/ru/output-03.png" alt="Сколько каждый пункт списка прибавил к COMET модели шестого урока. Больше всего дали большая модель, удвоенное число шагов и новые предложения. Усреднение чекпоинтов ничего не добавило к обычному дообучению, а с температурой 2 стало хуже, чем было" loading="lazy">

Если у вас есть своя маленькая модель, я бы делала в таком порядке.

1. **Прочитайте, что пишет учитель, до того как на этом учиться.** Несколько случайных пар и один простой подсчёт заняли минуты. Без них мы бы получили ученика, который из двух предложений может перевести только первое.
2. **Дайте ученику новые предложения.** Из всего списка они помогли маленькой модели больше всего. Берите их оттуда, где модель будет работать. Если переводить она будет письма в поддержку, пусть учитель переведёт такие письма.
3. **Возьмите модель побольше, если пользователи готовы подождать.** Лучший результат у 22,7 миллиона весов, но каждое предложение обходится больше чем вдвое дороже. И скорость обучения подберите заново.
4. **Учите дольше.** Скучно, зато работает, пока хватает данных.
5. **Усредните чекпоинты**, если скорость обучения у вас к концу не падает до нуля. Это бесплатно.
6. **Мягкие метки и ансамбли оставьте напоследок.** За ансамбль вы платите на каждом предложении. Мягкие метки больше чем вдвое удлинили обучение и здесь ничего не дали, но ведь и наши три учителя были ненамного лучше ученика. С сильным учителем, у которого тот же словарь, может выйти иначе. Ту самую NLLB дистиллировали как раз так.

Есть ещё один приём, как раз против ошибок из прошлого раздела. Всё делается наоборот. Берём текст, который люди написали *по-русски*, просим модель перевести его на английский и учимся на этих парах.

Это **обратный перевод** (back-translation)<sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Источник 11: Sennrich, R., Haddow, B., Birch, A. (2016). Improving Neural Machine Translation Models with Monolingual Data. ACL. Обратный перевод.">11</a>]</sup>. Ошибки машины теперь в английском тексте, а его ученик только читает. Писать по-русски он учится у людей, с их идиомами и с их «вы».

В Mozilla делают и то и другое. Мы сделали только ту половину, для которой уже были данные, миллионы английских предложений. Если у вас много текстов на том языке, *на который* вы переводите, начните с другой половины.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/10/ru/back-light.png" width="760" alt="Два способа сделать обучающие пары с помощью модели. При дистилляции английский текст написали люди, а русский пишет модель, и ученик учится писать по-русски как модель. При обратном переводе русский текст написали люди, а английский пишет модель. Ученик читает английский текст модели, а писать по-русски учится у людей" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/10/ru/back-dark.png" width="760" alt="Два способа сделать обучающие пары с помощью модели. При дистилляции английский текст написали люди, а русский пишет модель, и ученик учится писать по-русски как модель. При обратном переводе русский текст написали люди, а английский пишет модель. Ученик читает английский текст модели, а писать по-русски учится у людей" loading="lazy">

## 10. Сохраняем и публикуем
{: id="10-save-and-publish"}

```python
MODEL_DIR = WORK_DIR / "model"
MODEL_DIR.mkdir(exist_ok=True)
save_file(students[BEST].state_dict(), MODEL_DIR / "model.safetensors")
with open(hf_hub_download(f"xmarva/{START}", "config.json")) as f:
    (MODEL_DIR / "config.json").write_text(f.read())  # the same design as lesson 6's
print("saved:", sorted(path.name for path in MODEL_DIR.iterdir()))

MODEL_CARD = f"""---
license: cc-by-2.0
language: [en, ru]
tags: [translation, transformer, knowledge-distillation]
datasets: [xmarva/tfs-tatoeba-en-ru, xmarva/tfs-distillation-en-ru]
---
# A small English→Russian Transformer, distilled

Built in lesson 10 of the course "Transformers: from scratch to production":
https://github.com/mlsamurai/transformers-from-scratch

- lesson 6's model, trained further on people's translations and on those of opus-mt-en-ru
- COMET on the course's test set: {scores[BEST]["COMET"]:.4f}
- known habits: literal idioms, learned from its teacher, and «ты» to nearly everybody,
  which the teacher made worse
"""

HUB_USER = os.environ.get("TFS_HUB_USER")
hf_token = env.secret("HF_TOKEN")
if HUB_USER and hf_token and not SMOKE:
    api = HfApi(token=hf_token)
    model_repo = f"{HUB_USER}/tfs-transformer-en-ru-distilled"
    api.create_repo(model_repo, exist_ok=True)
    api.upload_folder(folder_path=str(MODEL_DIR), repo_id=model_repo)
    api.upload_file(path_or_fileobj=MODEL_CARD.encode(), path_in_repo="README.md",
                    repo_id=model_repo)
    print("published", model_repo)
else:
    print("not publishing; the course's copy is xmarva/tfs-transformer-en-ru-distilled")
```

<pre class="tfs-printed" markdown="0"><code>saved: [&#x27;config.json&#x27;, &#x27;model.safetensors&#x27;]
not publishing; the course&#x27;s copy is xmarva/tfs-transformer-en-ru-distilled</code></pre>

## Источники
{: id="references"}

1. {:#ref-1} Pavlov, E. (2022). [Training efficient neural network models for Firefox Translations](https://hacks.mozilla.org/2022/06/training-efficient-neural-network-models-for-firefox-translations/). Mozilla Hacks. Как это устроено сейчас: [mozilla/translations](https://github.com/mozilla/translations). <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Kim, Y., Rush, A. M. (2016). [Sequence-Level Knowledge Distillation](https://aclanthology.org/D16-1139/). EMNLP. *Переводчик учится на переводах большего переводчика.* <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Gordon, M. A., Duh, K. (2019). [Explaining Sequence-Level Knowledge Distillation as Data-Augmentation for Neural Machine Translation](https://arxiv.org/abs/1912.03334). <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Hinton, G., Vinyals, O., Dean, J. (2015). [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531). *Мягкие метки и температура.* <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Müller, R., Kornblith, S., Hinton, G. (2019). [When Does Label Smoothing Help?](https://arxiv.org/abs/1906.02629) NeurIPS. *И когда сглаживание меток мешает дистилляции.* <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Shen, Z., Liu, Z., Xu, D., Chen, Z., Cheng, K.-T., Savvides, M. (2021). [Is Label Smoothing Truly Incompatible with Knowledge Distillation: An Empirical Study](https://arxiv.org/abs/2104.00676). ICLR. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Kocmi, T., Zouhar, V., Federmann, C., Post, M. (2024). [Navigating the Metrics Maze: Reconciling Score Magnitudes and Accuracies](https://aclanthology.org/2024.acl-long.110/). ACL. <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Vaswani, A., et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Popel, M., Bojar, O. (2018). [Training Tips for the Transformer Model](https://arxiv.org/abs/1804.00247). *Сколько даёт усреднение чекпоинтов.* <a class="ref-back" href="#cite-9" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} NLLB Team (2022). [No Language Left Behind](https://arxiv.org/abs/2207.04672). <a class="ref-back" href="#cite-10" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} Sennrich, R., Haddow, B., Birch, A. (2016). [Improving Neural Machine Translation Models with Monolingual Data](https://aclanthology.org/P16-1009/). ACL. *Обратный перевод.* <a class="ref-back" href="#cite-11" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Tiedemann, J., Thottingal, S. (2020). [OPUS-MT: Building open translation services for the World](https://aclanthology.org/2020.eamt-1.61/). EAMT. *Наш учитель.*
13. {:#ref-13} Qwen Team (2024). [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), карточка модели.
14. {:#ref-14} [Tatoeba](https://tatoeba.org), предложения опубликованы под лицензией CC BY 2.0 FR.
{: .tfs-refs}

{% endraw %}
