---
layout: post
lang: ru
permalink: /ru/blog/2026/transformers-from-scratch-08-serving/
title: "Превращаем трансформер в сервис на FastAPI"
date: 2025-11-21 17:00:00
last_updated: 2026-11-02
description: "KV-кэш в лучевом поиске, int8, который себя не окупил, динамический батчинг и честная проверка под нагрузкой, сверенная с теорией очередей"
tags: [transformers-from-scratch, fastapi, inference, load-testing, queueing-theory]
categories: [machine-learning, system-design]
thumbnail: /assets/posts/tfs/08/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/tfs/08/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Трансформеры с нуля до продакшена</strong> · урок 8 из 10 · <a href="/teaching/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformers-from-scratch-08-serving-under-load">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformers-from-scratch/blob/main/notebooks/colab/08_serving.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformers-from-scratch">код на GitHub</a></p>

Превратите модель в сервис, и судить о ней станут по секундомеру. В ноябре 2006 года Грег Линден, который когда-то построил систему рекомендаций Amazon, выступал в Стэнфорде. На одном из его слайдов стояло «+100 мс → −1 % продаж @ Amazon», а рядом «+500 мс → −20 % трафика @ Google»<sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Linden, G. (2006). Make Data Useful, a talk at Stanford. The slide with Amazon&#x27;s 100 ms and Google&#x27;s 500 ms.">1</a>]</sup>.

С тех пор эти две строчки цитируют без устали, а оговорку к ним чаще всего опускают: в опыте Google на странице показывали ещё и тридцать результатов вместо десяти, так что измерили не одну медлительность, но и тяжесть страницы.

Через три года Google поставил чистый опыт, и добавочные 100–400 мс обошлись поиску в 0,2–0,6 % запросов<sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Brutlag, J. (2009). Speed Matters for Google Web Search. Google.">2</a>]</sup>. До легенды далеко, но эффект есть.

Вторая половина этой истории начинается, когда спрашивают сразу многие. Запрос, который в одиночку выполняется быстро, может застрять в очереди за чужими, а пользователю всё равно, считают его ответ или ещё только собираются. Да и значат медленные запросы больше, чем можно подумать по их доле.

Дин и Баррозу в статье о том, как обслуживает запросы Google, приводят такой расчёт. Пусть для ответа пользователю нужны сто серверов и каждый из них медлит один раз из ста. Тогда ждать медленного придётся 63 % пользователей<sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Dean, J., Barroso, L. A. (2013). The Tail at Scale. Communications of the ACM 56(2).">3</a>]</sup>. Поэтому одного среднего нам мало, и на этом уроке мы будем следить и за самыми медленными запросами.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/08/ru/hero-light.png" width="760" alt="Чем больше серверов должен дождаться запрос, тем чаще он оказывается медленным. Каждый сервер медлит один раз из ста; когда сервер один, медленных запросов 1 %, когда их десять, около 10 %, а когда сто, уже 63 %" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/08/ru/hero-dark.png" width="760" alt="Чем больше серверов должен дождаться запрос, тем чаще он оказывается медленным. Каждый сервер медлит один раз из ста; когда сервер один, медленных запросов 1 %, когда их десять, около 10 %, а когда сто, уже 63 %" loading="lazy">

Итак, поставим perevod за HTTP API и измерим его таким, каким его увидят пользователи: под нагрузкой. По дороге модель станет в несколько раз быстрее без единой перемены в переводах, а одно знаменитое средство для ускорения себя не оправдает. И ещё выяснится, что задержкой по большей части распоряжается очередь.

**Что мы сделаем**

1. Засечём время у настоящего переводчика и у нашего и выясним, на что оно уходит.
2. Перенесём KV-кэш из пятого урока в лучевой поиск perevod и убедимся, что ни один перевод от этого не изменился.
3. Попробуем квантование до int8, увидим по измерениям, что этой модели оно не помогает, и поймём почему.
4. Построим сервис на FastAPI, нагрузим его так, как нагружают пользователи, и сравним кривые с теорией очередей.
5. Добавим динамический батчинг и страницу на Gradio и выпустим perevod 0.2.0.

**Что понадобится**: обычный процессор, как и на седьмом уроке; бесплатных сеансов Kaggle без видеокарты хватит. Ноутбук скачивает opus-mt (300 МБ) для сравнения и модель седьмого урока (40 МБ), а работает примерно четверть часа. Две трети этого срока занимают нагрузочные испытания: они идут в реальном времени, и поторопить их нельзя.

На своём компьютере сервис можно вдобавок открыть в браузере, а в Kaggle и Colab ноутбук обращается к нему из Python.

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
import asyncio
import math
import os
import random
import shutil
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

for package in ["sacrebleu", "httpx"]:  # Kaggle has them, Colab may not
    if importlib.util.find_spec(package) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])
import httpx
import sacrebleu

print("CPU cores Python sees:", os.cpu_count())
print("threads PyTorch uses:", torch.get_num_threads())
```

<pre class="tfs-printed" markdown="0"><code>CPU cores Python sees: 4
threads PyTorch uses: 2</code></pre>

## 1. Сколько длится перевод
{: id="1-how-long-a-translation-takes"}

Начнём с настоящего переводчика на этой же машине. Модель opus-mt-en-ru, с которой мы сравниваем себя весь курс, — трансформер Marian с шестью слоями в энкодере и шестью в декодере, обученный на миллионах пар предложений. Переводить она будет по одному предложению, как пришлось бы сервису, к которому запросы приходят поодиночке, и с тем самым лучевым поиском, с которым её выпустили:

```python
from transformers import MarianMTModel, MarianTokenizer

OPUS = "Helsinki-NLP/opus-mt-en-ru"
opus_tokenizer = MarianTokenizer.from_pretrained(OPUS)
opus = MarianMTModel.from_pretrained(OPUS).eval()

DATA_REVISION = "540be5b93bf77cd0846b02d55f2558a5596887a9"
test_path = hf_hub_download("xmarva/tfs-tatoeba-en-ru", "data/test.parquet",
                            repo_type="dataset", revision=DATA_REVISION)
test = pd.read_parquet(test_path)
probe = list(test.sample(30, random_state=SEED).en)


@torch.inference_mode()
def opus_translate(sentence):
    batch = opus_tokenizer([sentence], return_tensors="pt")
    output = opus.generate(**batch, num_beams=4, max_new_tokens=128)
    return opus_tokenizer.decode(output[0], skip_special_tokens=True)


def latencies(translate, sentences):
    times = []
    for sentence in sentences:
        start = time.perf_counter()
        translate(sentence)
        times.append(time.perf_counter() - start)
    return np.array(times)


opus_times = latencies(opus_translate, probe)
n_opus = sum(parameter.numel() for parameter in opus.parameters())
print(f"opus-mt: {n_opus / 1e6:.0f}M parameters, "
      f"median {np.median(opus_times) * 1000:.0f} ms per sentence")
```

<pre class="tfs-printed" markdown="0"><code>opus-mt: 77M parameters, median 264 ms per sentence</code></pre>

Теперь perevod, пакет седьмого урока. Его исходники лежат в репозитории курса, и мы возьмём оттуда наш прошлый выпуск, по его тегу. Хватит одной папки `perevod/`: копия выйдет небольшой, а работать мы весь урок будем только в ней.

```python
REPO = WORK_DIR / "course"
shutil.rmtree(REPO, ignore_errors=True)
URL = "https://github.com/mlsamurai/transformers-from-scratch"
QUIET = ["-c", "advice.detachedHead=false"]
subprocess.run(["git", *QUIET, "clone", "-q", "--depth", "1", "--branch", "perevod-v0.1.0",
                "--filter=blob:none", "--sparse", URL, str(REPO)], check=True)
subprocess.run(["git", "sparse-checkout", "set", "perevod"], cwd=REPO, check=True)
os.chdir(REPO)


def write(path, text):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text.lstrip("\n"), encoding="utf-8")


!{sys.executable} -m pip install -q ./perevod
importlib.invalidate_caches()

import perevod
from perevod import Translator

translator = Translator.from_pretrained(device="cpu")
n_ours = sum(parameter.numel() for parameter in translator.model.parameters())
ours_times = latencies(translator, probe)
print(f"perevod {perevod.__version__}: {n_ours / 1e6:.1f}M parameters, "
      f"median {np.median(ours_times) * 1000:.0f} ms")
```

<pre class="tfs-printed" markdown="0"><code>  Installing build dependencies ... done
  Getting requirements to build wheel ... done
  Preparing metadata (pyproject.toml) ... done
  Building wheel for perevod (pyproject.toml) ... done
perevod 0.1.0: 9.6M parameters, median 73 ms</code></pre>

Наша модель в восемь раз меньше и в три с половиной раза быстрее. Почему же не в восемь? Потому что `generate` у opus-mt хранит KV-кэш (приём из пятого урока), а у perevod 0.1.0 кэша нет. Он появится в разделе 3.

Предложение меньше чем за десятую долю секунды. На этом впору бы и закончить, но рано, и причин тому две.

Во-первых, время перевода зависит от длины предложения, и следующий раздел покажет, как сильно. Во-вторых, никто не станет подавать сервису предложения по одному: он переводит всё, что приходит, и тогда, когда оно приходит. К чему это ведёт, увидим в разделе 7.

## 2. На что уходит время
{: id="2-where-a-translation-spends-its-time"}

Перевод складывается из двух очень разных вычислений. Энкодер читает английское предложение один раз, все позиции параллельно.

Декодер пишет по-русски по одному токену, и каждый токен стоит ещё одного прохода через декодер. Засечём время энкодера и декодера на одном длинном предложении, токен за токеном:

```python
from perevod import decoding

model, tokenizer = translator.model, translator.tokenizer
LONG = ("The European Central Bank raised interest rates by a quarter of a percentage "
        "point on Thursday, citing persistent inflation in the services sector.")
src = torch.tensor([decoding.source_ids(tokenizer, LONG, model.config.max_len)])
pad_id, bos, eos = decoding.special_ids(tokenizer)

with torch.inference_mode():
    start = time.perf_counter()
    memory = model.encode(src)
    encode_ms = (time.perf_counter() - start) * 1000
    written = torch.full((1, 1), bos)
    plain_steps = []
    for _ in range(100):  # past the end of the translation too: only the clock matters here
        start = time.perf_counter()
        next_id = model.decode(written, memory, src)[:, -1].argmax(dim=-1)
        plain_steps.append((time.perf_counter() - start) * 1000)
        written = torch.cat([written, next_id[:, None]], dim=1)
print(f"encoder: {encode_ms:.1f} ms for {src.shape[1]} tokens")
print(f"decoder step 1: {plain_steps[0]:.1f} ms, step 100: {plain_steps[99]:.1f} ms")
```

<pre class="tfs-printed" markdown="0"><code>encoder: 6.6 ms for 39 tokens
decoder step 1: 5.4 ms, step 100: 16.5 ms</code></pre>

Все английские токены энкодер прочитывает примерно за то же время, за какое декодер делает один шаг. А шагов у декодера столько, сколько в переводе русских токенов, так что почти всё время уходит на него. И чем длиннее становится перевод, тем медленнее каждый новый шаг.

Декодер каждый раз получает всё, что уже написано, и ради оценок одного следующего токена заново обсчитывает все предыдущие позиции. На шаге $$t$$ это $$t$$ позиций, а на весь перевод из $$T$$ токенов приходится

$$1 + 2 + \dots + T = \frac{T(T+1)}{2}$$

позиций, а значит, предложению вдвое длиннее их нужно вчетверо больше. На часах разница скромнее. На сотом шаге позиций в сто раз больше, чем на первом, а времени уходит больше лишь в несколько раз: одна короткая последовательность оставляет процессор почти без дела, и главную долю времени съедают постоянные расходы на каждый вызов.

Лучевой поиск ведёт для каждого предложения в батче сразу четыре гипотезы, четыре варианта перевода, и там время зависит прежде всего от числа позиций. Насколько сильно, измерит следующий раздел.

На пятом уроке мы с этим уже столкнулись и для жадного декодирования нашли управу, **KV-кэш**. А perevod 0.1.0 вышел без кэша, потому что седьмой урок перенёс в пакет самое простое декодирование. У лучевого поиска, которым пакет переводит по умолчанию, кэша и вовсе никогда не было.

## 3. KV-кэш переезжает в пакет
{: id="3-the-kv-cache-in-the-package"}

Мысль пятого урока умещается в одну фразу: на шаге $$t$$ запросу нового токена нужны ключи и значения всех предыдущих позиций, а раз они, однажды посчитанные, больше не меняются, мы храним их для каждого слоя и считаем только ключ и значение нового токена. Ключи и значения перекрёстного внимания зависят от одного лишь исходного предложения, поэтому и считать их достаточно один раз на предложение.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/08/ru/kv-step-light.png" width="760" alt="Пятый шаг декодирования без кэша и с кэшем. Без кэша декодер обсчитывает все пять токенов и заново вычисляет ключи и значения первых четырёх. С кэшем он обсчитывает один пятый токен, дописывает его ключ и значение в кэш и смотрит на все пять" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/08/ru/kv-step-dark.png" width="760" alt="Пятый шаг декодирования без кэша и с кэшем. Без кэша декодер обсчитывает все пять токенов и заново вычисляет ключи и значения первых четырёх. С кэшем он обсчитывает один пятый токен, дописывает его ключ и значение в кэш и смотрит на все пять" loading="lazy">

Лучевой поиск добавляет трудность, которой на пятом уроке не было. После каждого шага уцелевших отбирают заново, и у одной гипотезы могут остаться две наследницы, а у другой ни одной.

Каждый уцелевший луч продолжает историю своего родителя, значит, и в кэше ему положена родительская строка. Поэтому перед следующим шагом строки кэша переставляют вслед за родителями:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/08/ru/beam-reorder-light.png" width="760" alt="После каждого шага кэш следует за уцелевшими гипотезами. В поиске с тремя лучами три лучших продолжения выросли из строк 0, 0 и 2: гипотеза из строки 1 выбыла, а у гипотезы из строки 0 две наследницы. Кэш собирают заново по индексу [0, 0, 2], и в строке каждого нового луча оказываются ключи и значения его родителя" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/08/ru/beam-reorder-dark.png" width="760" alt="После каждого шага кэш следует за уцелевшими гипотезами. В поиске с тремя лучами три лучших продолжения выросли из строк 0, 0 и 2: гипотеза из строки 1 выбыла, а у гипотезы из строки 0 две наследницы. Кэш собирают заново по индексу [0, 0, 2], и в строке каждого нового луча оказываются ключи и значения его родителя" loading="lazy">

Вот новый `decoding.py` пакета perevod. Вспомогательные функции в начале файла остались от седьмого урока:

```python
%%writefile perevod/src/perevod/decoding.py
# Greedy decoding and beam search of lesson 3, batched as in lesson 4, with lesson 5's KV
# cache: every step feeds the decoder only the newest token. A source longer than the
# model's positions is cut to fit, instead of failing inside the model.

import torch
import torch.nn.functional as F

from .model import apply_rope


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

<pre class="tfs-printed" markdown="0"><code>Overwriting perevod/src/perevod/decoding.py</code></pre>

Функция `attend` выполняет один подслой внимания для последнего токена. Работает она с модулями `Attention` самой модели, так что веса прежние, новый только порядок действий.

В самовнимании она вращает запрос и ключ этого токена с помощью RoPE и дописывает ключ и значение в кэш. Каузальная маска не нужна: запрос всего один, от последнего токена, а в кэше лежит одно лишь его прошлое.

Для перекрёстного внимания кэш считают один раз, по исходному предложению, и помечают словом `"fixed"`, чтобы к нему ничего не дописывали:

```python
%%writefile -a perevod/src/perevod/decoding.py


def attend(attention, x, cache, mask, angles):
    # one attention sublayer for the newest token; the cache holds everything before it
    q = attention.split_heads(attention.w_q(x))
    if angles is not None:  # RoPE: self-attention rotates queries and keys by position
        q = apply_rope(q, angles)
    if "fixed" not in cache:  # self-attention: add the new token's key and value
        k = attention.split_heads(attention.w_k(x))
        v = attention.split_heads(attention.w_v(x))
        if angles is not None:
            k = apply_rope(k, angles)
        if "k" in cache:
            k = torch.cat([cache["k"], k], dim=2)
            v = torch.cat([cache["v"], v], dim=2)
        cache["k"], cache["v"] = k, v
    out = F.scaled_dot_product_attention(q, cache["k"], cache["v"], attn_mask=mask)
    batch, _, length, _ = out.shape
    return attention.w_o(out.transpose(1, 2).reshape(batch, length, -1))
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/decoding.py</code></pre>

Функция `decode_step` прогоняет декодер из `model.py` для одного токена, и порядок в ней прежний: нормализация перед подслоем, самовнимание, перекрёстное внимание, полносвязный слой. Вычисления модели повторены за её пределами, а это долг. Если изменится `model.py`, придётся менять и эту функцию. Стоит о ней забыть, и два декодера разойдутся, но тогда упадёт эталонный тест седьмого урока.

```python
%%writefile -a perevod/src/perevod/decoding.py


def new_caches(model, memory):
    # per decoder layer: an empty self-attention cache, and the cross-attention's keys and
    # values, which depend only on the source and are computed once
    caches = []
    for layer in model.decoder:
        attention = layer.cross_attention
        k = attention.split_heads(attention.w_k(memory))
        v = attention.split_heads(attention.w_v(memory))
        caches.append({"self": {}, "cross": {"fixed": True, "k": k, "v": v}})
    return caches


def decode_step(model, token, memory_mask, caches, position):
    # the decoder of model.py, in the same order, for one new token; dropout is off anyway
    x = model.embed(token)
    angles = model.angles[position : position + 1]
    for layer, cache in zip(model.decoder, caches, strict=True):
        x = x + attend(layer.self_attention, layer.norm1(x), cache["self"], None, angles)
        x = x + attend(layer.cross_attention, layer.norm2(x), cache["cross"], memory_mask,
                       None)
        x = x + layer.feed_forward(layer.norm3(x))
    return (model.decoder_norm(x) @ model.embedding.weight.T)[:, -1]
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/decoding.py</code></pre>

Функция `reorder` перемещает сохранённые ключи и значения вслед за гипотезами, как на картинке выше. Она управляется с обоими видами кэша, поэтому ключи и значения исходного текста тоже не отстают от своего предложения.

```python
%%writefile -a perevod/src/perevod/decoding.py


def reorder(caches, rows):
    # the cached keys and values follow their hypotheses: row r of the new caches is row
    # rows[r] of the old ones
    for cache in caches:
        for part in cache.values():
            for key in ("k", "v"):
                if key in part:
                    part[key] = part[key][rows]
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/decoding.py</code></pre>

Жадное декодирование с кэшем повторяет `greedy_cached` из пятого урока, только работает батчами:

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
        memory_mask = (src != pad_id)[:, None, None, :]
        caches = new_caches(model, model.encode(src))
        token = torch.full((len(indices), 1), bos, device=device)
        written = []
        done = torch.zeros(len(indices), dtype=torch.bool, device=device)
        for position in range(max_tokens):
            scores = decode_step(model, token, memory_mask, caches, position)
            next_ids = scores.argmax(dim=-1)
            next_ids[done] = pad_id  # a finished sentence only collects padding
            written.append(next_ids)
            done |= next_ids == eos
            token = next_ids[:, None]
            if done.all():
                break
        written = torch.stack(written, dim=1)
        for row, i in enumerate(indices):
            ids = []
            for token_id in written[row].tolist():
                if token_id in (eos, pad_id):
                    break
                ids.append(token_id)
            translations[i] = tokenizer.decode(ids)
    return translations
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/decoding.py</code></pre>

Лучевой поиск шаг в шаг повторяет третий урок, а перемен в нём две: гипотеза помнит свою строку в кэше, и перед каждым шагом строки кэша переставляются.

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
        memory_mask = (src != pad_id)[:, None, None, :]
        caches = new_caches(model, model.encode(src))
        # per sentence: (tokens so far, total log-probability, its row in the caches)
        beams = []
        for k in range(len(indices)):
            beams.append([([bos], 0.0, k)])
        finished = [[] for _ in indices]
        active = [True for _ in indices]
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/decoding.py</code></pre>

Каждый шаг делает три дела. Сначала он собирает номера строк кэша у всех живых гипотез, чьи предложения ещё переводятся, и перестраивает кэш по этим номерам.

После первого шага такая перестройка превращает единственную строку предложения в отдельные строки для каждой гипотезы, а позже готовые предложения выбывают и уносят свои строки с собой. Когда строки расставлены, декодер работает сразу для всех живых гипотез, и каждая получает `beam_size` лучших следующих токенов.

Наконец, каждую гипотезу продолжают каждым из её токенов, а получившихся кандидатов сортируют внутри предложения. Те, что закончились на `<eos>`, откладываются как готовые, а из остальных выживают `beam_size` лучших. Предложение закончено, когда у него набралось `beam_size` готовых гипотез.

```python
%%writefile -a perevod/src/perevod/decoding.py

        for position in range(max_tokens):
            rows, owners, last = [], [], []
            for k in range(len(indices)):
                if active[k]:
                    for tokens, _, row in beams[k]:
                        rows.append(row)
                        owners.append(k)
                        last.append(tokens[-1])
            if not rows:
                break
            reorder(caches, torch.tensor(rows, device=device))
            token = torch.tensor(last, device=device)[:, None]
            owner = torch.tensor(owners, device=device)
            scores = decode_step(model, token, memory_mask[owner], caches, position)
            top = scores.float().log_softmax(dim=-1).topk(beam_size)
            values, ids = top.values.tolist(), top.indices.tolist()

            row = 0
            for k in range(len(indices)):
                if not active[k]:
                    continue
                candidates = []
                for tokens, total, _ in beams[k]:
                    for log_p, token_id in zip(values[row], ids[row], strict=True):
                        candidates.append((tokens + [token_id], total + log_p, row))
                    row += 1
                candidates.sort(key=lambda candidate: candidate[1], reverse=True)
                beams[k] = []
                for tokens, total, parent in candidates:
                    if tokens[-1] == eos:
                        finished[k].append((tokens, total))
                    else:
                        beams[k].append((tokens, total, parent))
                    if len(beams[k]) == beam_size:
                        break
                if len(finished[k]) >= beam_size:
                    active[k] = False
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/decoding.py</code></pre>

Под конец каждое предложение получает лучшую из своих гипотез по оценке с поправкой на длину, как на третьем уроке:

```python
%%writefile -a perevod/src/perevod/decoding.py

        for k, i in enumerate(indices):

            def normalized(candidate):
                tokens, total = candidate[0], candidate[1]
                return total / length_penalty(len(tokens) - 1, alpha)  # without <bos>

            best = max(finished[k] or beams[k], key=normalized)
            translations[i] = tokenizer.decode(best[0][1:])  # decode drops <eos>
    return translations
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/decoding.py</code></pre>

Теперь в файле новый код, а в установленном пакете всё ещё старый, и ненадолго это нам на руку. Старый модуль уже импортирован под именем `decoding`, а новый файл можно загрузить рядом под другим именем.

```python
def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


old = decoding  # perevod 0.1.0, as installed
new = load_module("perevod.decoding_new", "perevod/src/perevod/decoding.py")
print("old:", old.__file__)
print("new:", new.__file__)
```

<pre class="tfs-printed" markdown="0"><code>old: /usr/local/lib/python3.13/dist-packages/perevod/decoding.py
new: /kaggle/working/tfs/course/perevod/src/perevod/decoding.py</code></pre>

Кэш не вправе изменить ни одного перевода. Проверим это с лучевым поиском на 500 предложениях из тестовых данных и на 30 из новостного набора, знакомого по седьмому уроку. Старый код против нового:

```python
from sacrebleu.utils import get_source_file

tatoeba = test.sample(500, random_state=SEED)
news_file = Path(get_source_file("wmt20", "en-ru"))
news = random.Random(SEED).sample(news_file.read_text(encoding="utf-8").splitlines(), 30)

rows = []
for name, sentences in [("Tatoeba", list(tatoeba.en)), ("WMT20 news", news)]:
    start = time.perf_counter()
    before = old.beam_search(model, tokenizer, sentences)
    middle = time.perf_counter()
    after = new.beam_search(model, tokenizer, sentences)
    end = time.perf_counter()
    assert after == before, name
    rows.append({"test set": name, "sentences": len(sentences),
                 "without the cache, s": middle - start, "with it, s": end - middle,
                 "faster": (middle - start) / (end - middle)})
speed = pd.DataFrame(rows)
display(table(speed))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">test set</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">sentences</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">without the cache, s</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">with it, s</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">faster</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tatoeba</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">500</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">22.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4.54</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">WMT20 news</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">68.38</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.77</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">18.16</td></tr></tbody></table></div>

<p class="takeaway" markdown="1">Переводы те же, слово в слово, но на Tatoeba они готовы в 4,54 раза быстрее, а на новостях в 18,16 раза.</p>

Так выглядит $$T^2$$ в деле. Предложения в Tatoeba короткие, и пересчитать несколько шагов недорого, а новостное предложение тянется на десятки шагов, и там пересчёт съедает почти всё время. То же самое видно по времени шагов из раздела 2:

```python
with torch.inference_mode():
    memory_mask = (src != pad_id)[:, None, None, :]
    caches = new.new_caches(model, model.encode(src))
    token = torch.full((1, 1), bos)
    cached_steps = []
    for position in range(100):
        start = time.perf_counter()
        scores = new.decode_step(model, token, memory_mask, caches, position)
        next_id = scores.argmax(dim=-1)
        cached_steps.append((time.perf_counter() - start) * 1000)
        token = next_id[:, None]

fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(range(1, 101), plain_steps, color=COLORS["dec"], label="recompute everything")
ax.plot(range(1, 101), cached_steps, color=COLORS["enc"], label="with the KV cache")
ax.set_xlabel("decoding step")
ax.set_ylabel("ms per step")
ax.set_ylim(bottom=0)
ax.set_title("One decoding step, on a CPU")
ax.legend(frameon=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/08/ru/output-01.png" alt="С KV-кэшем шаг декодирования не дорожает. Когда всё пересчитывается заново, время шага растёт от 5 с небольшим миллисекунд до 16–17 к сотому шагу, а с кэшем держится между 3 и 4" loading="lazy">

Без кэша шаг тем медленнее, чем длиннее перевод, а с кэшем все шаги стоят примерно одинаково.

## 4. Квантование до int8, которое не окупилось
{: id="4-int8-quantization-measured"}

Следующее средство, за которое хватаются все, кому нужна скорость, называется **квантованием**: веса хранят 8-битными целыми вместо 32-битных чисел с плавающей запятой и умножают тоже в целых. Каждая матрица весов получает свой масштаб $$s$$, при котором $$w \approx s \cdot q$$, а $$q$$ принимает целые значения от −128 до 127.

Динамическое квантование в PyTorch умещается в один вызов. Веса каждого `nn.Linear` превращаются в int8 раз и навсегда, а вход измеряют и масштабируют тем же способом при каждом вызове, потом умножают в целых числах и переводят результат обратно<sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: PyTorch: dynamic quantization, CPU threading.">4</a>]</sup>.

```python
from torch.ao.quantization import quantize_dynamic

engines = torch.backends.quantized.supported_engines
if torch.backends.quantized.engine == "none" and "qnnpack" in engines:  # ARM, e.g. a Mac
    torch.backends.quantized.engine = "qnnpack"
quantized = quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
sentences = list(tatoeba.en)
start = time.perf_counter()
fp32 = new.beam_search(model, tokenizer, sentences)
fp32_seconds = time.perf_counter() - start
start = time.perf_counter()
int8 = new.beam_search(quantized, tokenizer, sentences)
int8_seconds = time.perf_counter() - start
changed = sum(a != b for a, b in zip(fp32, int8))
fp32_chrf = sacrebleu.corpus_chrf(fp32, [list(tatoeba.ru)]).score
int8_chrf = sacrebleu.corpus_chrf(int8, [list(tatoeba.ru)]).score
print(f"float32: {fp32_seconds:.1f} s, chrF {fp32_chrf:.1f}")
print(f"int8:    {int8_seconds:.1f} s, chrF {int8_chrf:.1f}, {changed} of {len(sentences)} "
      "translations changed")
```

<pre class="tfs-printed" markdown="0"><code>float32: 4.9 s, chrF 61.0
int8:    4.8 s, chrF 59.9, 178 of 500 translations changed</code></pre>

Скорость почти прежняя, а качество просело. Ускорение, которое сулит int8, берётся из умножения больших матриц: возить из памяти 8-битные числа куда легче, чем 32-битные. Посчитаем, на что уходит работа одного шага декодирования в нашей модели, слой за слоем:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/08/ru/step-flops-light.png" width="760" alt="Больше половины работы одного шага уходит на выходную проекцию. Ей достаётся 59 % умножений со сложением, это больше, чем всем проекциям внимания вместе. Динамическое квантование переводит в int8 только слои nn.Linear, а выходная проекция, которая пользуется матрицей эмбеддингов, остаётся во float32" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/08/ru/step-flops-dark.png" width="760" alt="Больше половины работы одного шага уходит на выходную проекцию. Ей достаётся 59 % умножений со сложением, это больше, чем всем проекциям внимания вместе. Динамическое квантование переводит в int8 только слои nn.Linear, а выходная проекция, которая пользуется матрицей эмбеддингов, остаётся во float32" loading="lazy">

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Выходная проекция на 16 000 токенов словаря забирает 59 % умножений со сложением в каждом шаге, а `nn.Linear` там нет вовсе. На этом месте модель ещё раз пользуется матрицей эмбеддингов, и квантование до неё не дотрагивается.
</div>

Даже если бы int8 сделал все `nn.Linear` бесплатными, больше половины работы осталось бы во float32. А слои, до которых квантование всё-таки дотягивается, шириной всего 256. На таких маленьких целочисленная арифметика не успевает отыграть расходы на измерение и масштабирование входа при каждом вызове.

На модели такого размера и на таком процессоре квантование портит качество и ничего не даёт взамен, поэтому в perevod 0.2.0 его нет. (PyTorch переносит квантование в библиотеку `torchao`, о чём ячейка и предупреждает, но арифметика от нового API другой не станет.)

## 5. Батчи и потоки
{: id="5-batches-and-threads"}

Процессор любит матрицы покрупнее: на них он успевает за секунду больше. Постоянные расходы на вызов и чтение весов из памяти оплачиваются один раз на батч, а поодиночке за них платило бы каждое предложение. Измерим пропускную способность perevod при батчах разного размера, на 256 предложениях.

`beam_search` собирает в батч предложения похожей длины, чтобы ни одно не дожидалось соседа, который намного длиннее, так что числа ниже описывают лучший случай:

```python
sentences = list(test.sample(256, random_state=SEED + 1).en)
rows = []
for batch_size in [1, 2, 4, 8, 16, 32, 64]:
    start = time.perf_counter()
    new.beam_search(model, tokenizer, sentences, batch_size=batch_size)
    seconds = time.perf_counter() - start
    rows.append({"batch": batch_size, "sentences per second": len(sentences) / seconds,
                 "ms per batch": 1000 * seconds / math.ceil(len(sentences) / batch_size)})
by_batch = pd.DataFrame(rows)
display(table(by_batch, digits=1))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">batch</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">sentences per second</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per batch</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">18.4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">54.2</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">28.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">70.7</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">43.0</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">93.0</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">56.3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">142.2</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">72.2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">221.6</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">82.6</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">387.4</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">83.4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">767.2</td></tr></tbody></table></div>

<p class="takeaway" markdown="1">От одного предложения к шестнадцати пропускная способность растёт вчетверо, с 18 предложений в секунду до 72. Батч из шестнадцати переводится всего в четыре раза дольше одного предложения.</p>

На этом факте держится вся вторая половина урока: перевести шестнадцать предложений разом стоит примерно столько же, сколько четыре поодиночке. После шестнадцати выигрыш выдыхается.

Батч из 64 выдаёт 83 предложения в секунду вместо 72, но занимает три четверти секунды, и ждать их приходится каждому предложению в нём. Поэтому батчи сервера остановятся на шестнадцати.

PyTorch делит умножение матриц ещё и между потоками процессора. Напрашивается мысль, что чем потоков больше, тем лучше, но у таблицы на этот счёт своё мнение:

```python
threads_before = torch.get_num_threads()
rows = []
for threads in [1, 2, 4]:
    torch.set_num_threads(threads)
    start = time.perf_counter()
    new.beam_search(model, tokenizer, sentences[:128], batch_size=16)
    rows.append({"threads": threads, "seconds": time.perf_counter() - start})
torch.set_num_threads(threads_before)
display(table(pd.DataFrame(rows)))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">threads</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">seconds</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3.34</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.08</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2.15</td></tr></tbody></table></div>

В бесплатном сеансе Kaggle Python видит четыре ядра, но физических среди них два, и на каждом по два аппаратных потока, которые большей частью просто сменяют друг друга. PyTorch запускает по потоку на физическое ядро, здесь их два, и четыре потока ничего к этому не добавляют.

На этой машине PyTorch с числом потоков угадал, а на другой может и промахнуться. Контейнер, запущенный с `--cpus=2`, всё равно показывает процессу все ядра хозяйской машины, и PyTorch заводит по потоку на каждое её физическое ядро.

Проверьте это число на той машине, где будет работать сервис, и если оно неверное, задайте своё: вызовом `torch.set_num_threads(n)` в коде или переменной окружения `OMP_NUM_THREADS`, пока процесс ещё не запущен<sup class="cite">[<a href="#ref-4" id="cite-5" data-ref="4" aria-label="Источник 4: PyTorch: dynamic quantization, CPU threading.">4</a>]</sup>.

## 6. Сервис на FastAPI
{: id="6-a-fastapi-service"}

Командная строка загружает модель при каждом вызове, а загрузка, как мы измерили на седьмом уроке, обходится дороже самого перевода. **Сервис** загружает её один раз и отвечает на запросы по HTTP, пока его не остановят.

В Python сервис складывается из двух программ. Сервер, у нас это [uvicorn](https://www.uvicorn.org), слушает порт, разбирает HTTP и передаёт каждый запрос приложению. А что ответить, решает само приложение, написанное на [FastAPI](https://fastapi.tiangolo.com).

(Договор между ними называется ASGI, и это имя ещё попадётся вам в сообщениях об ошибках.) Функция приложения, которую вызывают для определённого адреса, называется **обработчиком** (handler).

У нас обработчиков два. POST на `/translate` принимает тело в формате JSON вида `{"text": "..."}`, а GET на `/health` сообщает любому, кто спросит, что сервис работает.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/08/ru/service-light.png" width="760" alt="Путь запроса через perevod-server. HTTP-запрос приходит в uvicorn и FastAPI, там его проверяют и ставят в очередь; батчер забирает запросы, пришедшие за несколько миллисекунд, переводит их одним батчем в отдельном потоке и возвращает каждому запросу его собственный перевод" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/08/ru/service-dark.png" width="760" alt="Путь запроса через perevod-server. HTTP-запрос приходит в uvicorn и FastAPI, там его проверяют и ставят в очередь; батчер забирает запросы, пришедшие за несколько миллисекунд, переводит их одним батчем в отдельном потоке и возвращает каждому запросу его собственный перевод" loading="lazy">

FastAPI опирается на pydantic, который превращает класс с типизированными полями в проверку. Если тело запроса под описание не подходит, его отвергнут, с объяснением, раньше, чем начнёт работать наш код.

Модель читает не больше 256 токенов, по-английски это около тысячи знаков, поэтому более длинный текст API не примет: лучше отказать, чем молча обрезать. Настоящий сервис разбил бы длинный текст на предложения и перевёл их по одному.

```python
%%writefile perevod/src/perevod/server.py
import argparse
import asyncio
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from . import __version__
from .translator import MODEL, Translator


class TranslateRequest(BaseModel):
    # the model reads at most 256 tokens, about a thousand characters of English
    text: str = Field(max_length=1000, examples=["Tom is afraid of the dark."])


class TranslateResponse(BaseModel):
    translation: str
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/src/perevod/server.py</code></pre>

Открытых запросов бывает много сразу, а модель должна получать их батчами, по одному батчу за раз. Между запросами и моделью стоит очередь, а живёт она в asyncio, той части Python, на которой работает uvicorn. У asyncio свой словарь, и без трёх слов из него в коде сервера ничего не разобрать.

Первое слово — **цикл событий** (event loop), один-единственный поток, который жонглирует всеми открытыми запросами: в нём uvicorn и выполняет приложение. Второе слово, **корутина**, означает функцию, объявленную через `async def`. На каждом `await` (в ожидании сети, очереди, таймера) она останавливается и пропускает вперёд других. Так один процесс держит сотни запросов, обходясь без сотен потоков.

Есть у этого устройства и оборотная сторона: код, который считает и ни разу не уступает место, останавливает весь цикл. Перевод длиной в 60 мс заморозил бы на 60 мс все остальные запросы. Поэтому модель работает в отдельном потоке, через `asyncio.to_thread`, а цикл ждёт её так же, как ждёт сеть.

Третье слово, **future**, обозначает коробку для результата, которого ещё нет: `await answer` стоит на месте, пока кто-нибудь не вызовет `answer.set_result(...)`, а потом возвращает то, что туда положили.

Из этих трёх слов и собран **батчер**, сборщик батчей. Каждый запрос кладёт в очередь свой текст вместе с пустым future и ждёт, когда тот наполнится. Батчер забирает из очереди первый запрос, когда бы тот ни пришёл, а за ним всё, что подоспеет за `max_wait` секунд (`wait_for` перестаёт ждать, когда остаток времени вышел), но не больше `max_batch` запросов.

При `max_batch=1` получается простая очередь, по одному запросу за раз. Теми же двумя настройками собирает батчи и сервер инференса NVIDIA Triton<sup class="cite">[<a href="#ref-5" id="cite-6" data-ref="5" aria-label="Источник 5: NVIDIA Triton: dynamic batcher.">5</a>]</sup>.

```python
%%writefile -a perevod/src/perevod/server.py


class Batcher:
    """Translates requests that arrive close together as one batch.

    A batch closes when it holds max_batch requests or max_wait seconds after its first one.
    """

    def __init__(self, translator, max_batch=16, max_wait=0.005):
        self.translator = translator
        self.max_batch, self.max_wait = max_batch, max_wait
        self.queue = asyncio.Queue()
        self.batch_sizes = []

    async def translate(self, text):
        answer = asyncio.get_running_loop().create_future()
        await self.queue.put((text, answer))
        return await answer  # until run() gives the future its result
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/server.py</code></pre>

```python
%%writefile -a perevod/src/perevod/server.py

    async def collect(self):
        batch = [await self.queue.get()]  # waits for the first request, however long
        deadline = time.monotonic() + self.max_wait
        while len(batch) < self.max_batch:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(self.queue.get(), remaining))
            except asyncio.TimeoutError:
                break
        return batch
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/server.py</code></pre>

Каждый собранный батч переводится в отдельном потоке, и каждому запросу батчер отдаёт его собственный перевод. Если перевод сорвался, ошибку получат все запросы батча, и никто не останется ждать вечно.

Проверки `done()` нужны для беды потише. Тот, кто спрашивал, мог перестать ждать, скажем, по таймауту, и тогда после него остаётся отменённый future. Попытка положить туда результат вызывает ошибку, и без проверки она оборвала бы `run()`. Все следующие запросы ждали бы тогда вечно, а `/health` как ни в чём не бывало отвечал бы «ok».

```python
%%writefile -a perevod/src/perevod/server.py

    async def run(self):
        while True:
            batch = await self.collect()
            self.batch_sizes.append(len(batch))
            texts = [text for text, _ in batch]
            try:  # in a thread, so that the event loop keeps serving requests meanwhile
                translations = await asyncio.to_thread(self.translator.translate, texts)
            except Exception as error:  # noqa: BLE001, every request of the batch gets it
                for _, answer in batch:
                    if not answer.done():
                        answer.set_exception(error)
                continue
            for (_, answer), translation in zip(batch, translations, strict=True):
                if not answer.done():  # done already if its caller stopped waiting
                    answer.set_result(translation)
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/server.py</code></pre>

Дальше само приложение. Функция `lifespan` выполняется при запуске сервера и при его остановке: она один раз загружает модель, запускает батчер фоновой задачей рядом с обработчиками (`create_task`), а в конце эту задачу отменяет.

В `app.state` обработчики находят батчер, а переключатель `demo` подключает страницу на Gradio из раздела 9.

```python
%%writefile -a perevod/src/perevod/server.py


def create_app(model=MODEL, revision=None, max_batch=16, max_wait=0.005, demo=False):
    @asynccontextmanager
    async def lifespan(app):
        # before yield: when the server starts; after it: when it stops
        translator = Translator.from_pretrained(model, revision)
        app.state.batcher = Batcher(translator, max_batch, max_wait)
        worker = asyncio.create_task(app.state.batcher.run())  # runs next to the handlers
        yield
        worker.cancel()

    app = FastAPI(title="perevod", version=__version__, lifespan=lifespan)

    @app.post("/translate")
    async def translate(request: TranslateRequest) -> TranslateResponse:
        translation = await app.state.batcher.translate(request.text)
        return TranslateResponse(translation=translation)

    @app.get("/health")
    async def health():
        return {"status": "ok", "version": __version__}

    if demo:
        import gradio as gr  # only the demo extra installs it

        from .demo import build_demo

        app = gr.mount_gradio_app(app, build_demo(app), path="/")
    return app
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/server.py</code></pre>

Запускать всё это будет команда `perevod-server`, а настройки батчера станут её параметрами:

```python
%%writefile -a perevod/src/perevod/server.py


def main(argv=None):
    parser = argparse.ArgumentParser(prog="perevod-server",
                                     description="Serve perevod over HTTP.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-batch", type=int, default=16, help="1 turns batching off")
    parser.add_argument("--max-wait-ms", type=float, default=5.0)
    parser.add_argument("--demo", action="store_true", help="serve a Gradio page at /")
    args = parser.parse_args(argv)

    import uvicorn  # only the serve extra installs it; the tests don't need it

    app = create_app(max_batch=args.max_batch, max_wait=args.max_wait_ms / 1000,
                     demo=args.demo)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
```

<pre class="tfs-printed" markdown="0"><code>Appending to perevod/src/perevod/server.py</code></pre>

Серверу нужны свои зависимости, но навязывать их всем незачем: `pip install "perevod[serve]"` ставит FastAPI и uvicorn, а простой `pip install perevod` остаётся таким же лёгким, как был. Новую команду, `perevod-server`, pip создаст при установке.

Версия становится 0.2.0, и отныне она записана в одном месте. Седьмой урок записал её дважды, в `pyproject.toml` и в `__init__.py`, а тест версии сличал ответ команды только со второй записью. При первом же выпуске записи могли разойтись, и ни один тест этого бы не заметил.

Теперь `pyproject.toml` объявляет версию динамической (`dynamic`), а hatchling, собирая wheel, читает её из `__init__.py`:

```python
write("perevod/pyproject.toml", """
[project]
name = "perevod"
dynamic = ["version"]  # read from src/perevod/__init__.py, see [tool.hatch.version]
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
serve = ["fastapi>=0.110", "uvicorn>=0.29"]
demo = ["fastapi>=0.110", "uvicorn>=0.29", "gradio>=4.40"]
test = ["pytest>=8", "ruff>=0.6", "sacrebleu>=2.4", "pandas>=2.0", "pyarrow>=14",
        "fastapi>=0.110", "httpx>=0.27"]

[project.scripts]
perevod = "perevod.cli:main"
perevod-server = "perevod.server:main"

[project.urls]
Source = "https://github.com/mlsamurai/transformers-from-scratch/tree/main/perevod"
Model = "https://huggingface.co/xmarva/perevod-en-ru"

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.version]
path = "src/perevod/__init__.py"  # the one place the version is written

[tool.pytest.ini_options]
markers = ["slow: downloads the published model and translates real sentences"]

[tool.ruff]
line-length = 92  # what a notebook cell shows: lesson 7 writes these files in its cells
""")
```

```python
%%writefile perevod/src/perevod/__init__.py
__version__ = "0.2.0"


def __getattr__(name):
    # `import perevod` stays light, so that --help and --version answer at once;
    # PyTorch is loaded only when someone asks for the translator
    if name == "Translator":
        from .translator import Translator

        return Translator
    raise AttributeError(f"module 'perevod' has no attribute {name!r}")
```

<pre class="tfs-printed" markdown="0"><code>Overwriting perevod/src/perevod/__init__.py</code></pre>

Дальше мы будем менять пакет на ходу, поэтому ставим его в **редактируемом** режиме (editable): вместо копии pip кладёт в site-packages указатель на `perevod/src`, и каждый процесс, который импортирует perevod, получает файлы в их нынешнем виде.

Для работы над самим пакетом так и надо. А копию, которая достанется пользователям, проверяет в CI то задание, что ставит собранный wheel, и в разделе 10 работы у него прибавится.

```python
!{sys.executable} -m pip install -q -e "./perevod[serve]"
```

<pre class="tfs-printed" markdown="0"><code>  Installing build dependencies ... done
  Checking if build backend supports build_editable ... done
  Getting requirements to build editable ... done
  Installing backend dependencies ... done
  Preparing editable metadata (pyproject.toml) ... done
  Building editable for perevod (pyproject.toml) ... done
</code></pre>

Сервис работает в собственном процессе. Функция `start_server` запускает такой процесс, отправляет всё, что он печатает, в файл журнала и ждёт, пока не ответит `/health`. Если же процесс завершится раньше, конец журнала окажется в сообщении об ошибке. Запустим сервер, пока с выключенным батчингом, и отправим ему предложение:

```python
def start_server(port, max_batch, max_wait_ms=5, demo=False):
    command = [sys.executable, "-m", "perevod.server", "--port", str(port),
               "--max-batch", str(max_batch), "--max-wait-ms", str(max_wait_ms)]
    if demo:
        command.append("--demo")
    log = Path(f"server-{port}.log")
    with log.open("w") as output:
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
    for _ in range(180):
        if process.poll() is not None:  # it exited: a port in use, a missing package...
            break
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health").status_code == 200:
                return process
        except httpx.HTTPError:
            pass
        time.sleep(1)
    process.kill()
    raise RuntimeError("the server did not start:\n" + log.read_text()[-2000:])


server = start_server(8001, max_batch=1)
URL = "http://127.0.0.1:8001/translate"
answer = httpx.post(URL, json={"text": "Nobody understands me."})
print(answer.status_code, answer.json())
refused = httpx.post(URL, json={"text": "word " * 2000})
print(refused.status_code, refused.json()["detail"][0]["msg"])
```

<pre class="tfs-printed" markdown="0"><code>200 {&#x27;translation&#x27;: &#x27;Никто меня не понимает.&#x27;}
422 String should have at most 1000 characters</code></pre>

На первый запрос пришёл перевод, а на слишком длинный текст сервис ответил кодом 422, которым HTTP сообщает «запрос понятен, но его содержимое не годится», и внятно объяснил причину. Наш код этого запроса даже не видел: FastAPI отверг его, сверившись с описанием `TranslateRequest`.

По тем же описаниям FastAPI строит `/docs`, интерактивную страницу, где любой может попробовать отправить запрос (на своём компьютере откройте в браузере http://127.0.0.1:8001/docs), и `/openapi.json`, описание для машин, по которому можно сгенерировать клиентов на других языках программирования:

```python
spec = httpx.get("http://127.0.0.1:8001/openapi.json").json()
for path, operations in spec["paths"].items():
    for method, operation in operations.items():
        print(method.upper(), path, "-", operation["summary"])
```

<pre class="tfs-printed" markdown="0"><code>POST /translate - Translate
GET /health - Health</code></pre>

## 7. Нагрузочное тестирование без самообмана
{: id="7-load-testing-without-fooling-yourself"}

Быстро ли отвечает сервис, когда им пользуются многие? Ради этого вопроса и затеян весь урок. Первым на ум приходит простой цикл: он отправляет запрос, ждёт ответа, записывает время и отправляет следующий, а чтобы изобразить толпу, таких циклов запускают несколько, параллельно.

Так работают инструменты с «виртуальными пользователями», которые дожидаются ответа, например Locust или обычные группы потоков (thread groups) в JMeter. Гил Тене придумал имя тому, что в этом способе неладно: **согласованный пропуск** (coordinated omission)<sup class="cite">[<a href="#ref-6" id="cite-7" data-ref="6" aria-label="Источник 6: Tene, G. (2013). Coordinated Omission, on the mechanical-sympathy list; and the talk How NOT to Measure Latency (2015).">6</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/08/ru/omission-light.png" width="760" alt="Одну и ту же заминку два испытателя видят по-разному. Сервер замирает на секунду. Пользователи, которые приходят в своём темпе, продолжают слать запросы, и четверть этих запросов оказывается медленной. Испытатель, который ждёт ответов, во время заминки не отправляет ничего, записывает один медленный запрос из тридцати двух и докладывает, что сервис почти никогда не тормозит" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/08/ru/omission-dark.png" width="760" alt="Одну и ту же заминку два испытателя видят по-разному. Сервер замирает на секунду. Пользователи, которые приходят в своём темпе, продолжают слать запросы, и четверть этих запросов оказывается медленной. Испытатель, который ждёт ответов, во время заминки не отправляет ничего, записывает один медленный запрос из тридцати двух и докладывает, что сервис почти никогда не тормозит" loading="lazy">

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Ловушка</p>

Когда сервер замирает, вместе с ним замирает и испытатель, который ждёт каждого ответа, и в записях у него остаётся один медленный запрос. Настоящие пользователи с сервером не сговариваются, и от них медленных запросов набрались бы десятки.
</div>

Выручает испытание с **открытым потоком запросов** (open loop, или открытая модель нагрузки). Время отправки каждого запроса назначают заранее, не оглядываясь на ответы, а задержку отсчитывают от того мгновения, когда запросу *полагалось* уйти.

Так устроены [wrk2](https://github.com/giltene/wrk2), который Тене написал ровно для этого, и те режимы [k6](https://grafana.com/docs/k6/latest/using-k6/scenarios/concepts/open-vs-closed/), где задают частоту запросов (arrival-rate executors). Когда пользователи приходят независимо друг от друга со средней частотой $$\lambda$$, их хорошо описывает **пуассоновский поток**, в котором промежутки между приходами распределены экспоненциально со средним $$1/\lambda$$:

```python
def arrival_times(rate, seconds, seed):
    rng = random.Random(seed)
    times, moment = [], rng.expovariate(rate)
    while moment < seconds:
        times.append(moment)
        moment += rng.expovariate(rate)  # exponential gaps: a Poisson process
    return times


async def load_test(url, rate, seconds, sentences, seed=0):
    # no connection limit: with httpx's default of 100, requests would queue in the
    # client and the test would blame the server; no timeout: a slow answer is a
    # measurement, not an error
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(timeout=None, limits=limits) as client:
        start = time.perf_counter()

        async def one(k, at):
            await asyncio.sleep(max(0.0, start + at - time.perf_counter()))
            response = await client.post(url, json={"text": sentences[k % len(sentences)]})
            response.raise_for_status()
            return time.perf_counter() - (start + at)  # from when it was due, not sent

        tasks = []
        for k, at in enumerate(arrival_times(rate, seconds, seed)):
            tasks.append(one(k, at))
        return np.array(await asyncio.gather(*tasks))
```

Каждому запросу отведена своя корутина: она спит до назначенного времени, а потом отправляет запрос. Если сервер медлит, корутины друг друга не ждут, совсем как пользователи.

`gather` запускает их все вместе и возвращает результаты по порядку. (В ноутбуке `await` можно писать прямо на верхнем уровне, а в скрипте понадобилось бы `asyncio.run(load_test(...))`.)

Два упрощения простительны уроку, но не настоящему выпуску. Генератор нагрузки делит с сервером два ядра, а в настоящем испытании его запускают на другой машине. И `raise_for_status` прекращает всё на первой же ошибке, хотя ошибки полагается считать наравне с задержками: у сервера, который быстро отвечает «500», задержка превосходная.

Начнём со **времени обслуживания** (service time), то есть с того, сколько сервер тратит на один запрос, когда никаких других нет. Для этого единственного измерения лучше всего подходит только что раскритикованный цикл с ожиданием (closed loop, или закрытая модель нагрузки): отправить запрос, дождаться ответа, отправить следующий.

Очереди при этом не бывает, поэтому каждое записанное время и есть время обслуживания. Возьмём пятьсот предложений из тех, что пойдут в испытание под нагрузкой, в том же порядке:

```python
traffic = list(test.sample(2_000, random_state=SEED + 2).en)
service_times, answers = [], []
with httpx.Client(timeout=None) as client:
    for sentence in traffic[:500]:
        start = time.perf_counter()
        response = client.post(URL, json={"text": sentence})
        service_times.append(time.perf_counter() - start)
        answers.append(response.json()["translation"])
service_times = np.array(service_times)
service = service_times.mean()
mu = 1 / service
median, p99 = np.percentile(service_times, [50, 99]) * 1000
print(f"service time: mean {service * 1000:.0f} ms, median {median:.0f} ms, "
      f"99th percentile {p99:.0f} ms")
print(f"one request at a time, at most {mu:.1f} requests per second")
slowest = service_times.argmax()
print(f"\nthe slowest, {service_times[slowest] * 1000:.0f} ms:")
print(traffic[slowest])
print(answers[slowest])
```

<pre class="tfs-printed" markdown="0"><code>service time: mean 60 ms, median 50 ms, 99th percentile 261 ms
one request at a time, at most 16.7 requests per second

the slowest, 777 ms:
I have not read it, but someone who has read the book &quot;On the origin of species&quot; by Charles Darwin guarantees that he claims that all living beings — plants, insects, reptiles, birds, dinosaurs, whales, man — descend from a common ancestor, from which they evolved, diversifying according to a law he calls &quot;natural selection&quot;.
Руководителями, которые утверждают, что он утверждает, что он утверждает, что он заявляет, что он утверждает, что он говорит, что не умеет читать все, которые предвзяваются в том, что он говорит, что он говорит, что всё равно что предлагал в том, что он говорит, что он говорит, что всё, что подслушивает, что он говорит, что он говорит, что всё, по происхождению, из которых предшествует, что он намеревает, что он не читает в том, что он утверждает, что он говорит, что он</code></pre>

Половина запросов укладывается примерно в 50 мс, среднее равно 60, а один из ста занимает больше четверти секунды.

На самый медленный ушло 777 мс, в пятнадцать раз больше медианы, и по переводу видно почему. На длинном предложении о Дарвине модель зациклилась, «он утверждает, что он утверждает…», и твердила своё, пока не упёрлась в предел из 128 токенов, а каждый токен стоит ещё одного шага декодера. Самые медленные запросы здесь — неудачи самой модели.

Сервер мог бы обуздать такие запросы, разрешив ответу быть лишь в несколько раз длиннее входа. В perevod этого нет, потому что ограничение изменило бы переводы, а нынешний выпуск обещает не менять ни одного.

У сервиса, который отвечает на запросы по одному, есть предел: $$\mu = 1/S$$ запросов в секунду, где $$S$$ — среднее время обслуживания. Испытаем его на разных долях этого предела, от пятой части до почти полной, по тридцать секунд на каждой.

Для каждой нагрузки напечатаем два **процентиля** задержки. Медианой, p50, называют задержку, в которую укладывается половина запросов. В 90-й процентиль, p90, укладываются девять запросов из десяти, а каждый десятый пользователь ждёт дольше.

Медлительности «один раз из ста» у Дина и Баррозу соответствует 99-й процентиль. Но за тридцать секунд наберётся самое большее несколько сотен запросов, и 99-й процентиль держался бы на считаных самых медленных. Перед настоящим выпуском нагрузку дают много минут подряд и смотрят на 99-й процентиль и ещё дальше.

```python
LOADS = [0.2, 0.4, 0.6, 0.7, 0.8, 0.9, 0.95]
one_at_a_time = {}
for load in LOADS:
    rate = load * mu
    one_at_a_time[rate] = await load_test(URL, rate, 30, traffic, seed=int(100 * load))
    p50, p90 = np.percentile(one_at_a_time[rate], [50, 90]) * 1000
    print(f"{rate:5.1f} requests/s, {load:.0%} of capacity: "
          f"p50 {p50:6.0f} ms, p90 {p90:6.0f} ms")
```

<pre class="tfs-printed" markdown="0"><code>  3.3 requests/s, 20% of capacity: p50     59 ms, p90    121 ms
  6.7 requests/s, 40% of capacity: p50     67 ms, p90    147 ms
 10.0 requests/s, 60% of capacity: p50     83 ms, p90    249 ms
 11.7 requests/s, 70% of capacity: p50     99 ms, p90    440 ms
 13.3 requests/s, 80% of capacity: p50    262 ms, p90   1527 ms
 15.0 requests/s, 90% of capacity: p50    192 ms, p90    719 ms
 15.8 requests/s, 95% of capacity: p50    366 ms, p90    874 ms</code></pre>

При нагрузке в пятую часть предела сервер отвечает примерно за время обслуживания: медиана равна 59 мс. Первым сдвигается хвост, то есть самые медленные запросы. При 60 % медиана выросла на 40 %, а 90-й процентиль удвоился.

<p class="takeaway" markdown="1">При 95 % медиана задержки в семь раз больше медианы времени обслуживания, и один запрос из десяти ждёт почти секунду, хотя модель работает ровно с той же скоростью, что и раньше. Всё остальное время ушло на очередь.</p>

Одна точка выбивается из ряда: при 80 % испытание вышло хуже, чем при 90 %. Медиана в нём достигла четверти секунды, а каждый десятый запрос ждал полторы секунды. Запомните эту точку, она ещё получит своё объяснение.

Прежде чем браться за теорию, проверим одну вещь. Машину мы делим с другими, и облачный процессор может замедлиться или ускориться прямо посреди измерений, когда соседи начинают или заканчивают работу.

Случись такое, измеренное время обслуживания относилось бы к одной машине, а испытания под нагрузкой к другой, и дальше ничего бы не сошлось. Прогоним ещё раз первые сто предложений, по одному:

```python
again = []
with httpx.Client(timeout=None) as client:
    for sentence in traffic[:100]:
        start = time.perf_counter()
        client.post(URL, json={"text": sentence}).raise_for_status()
        again.append(time.perf_counter() - start)
before, after = 1000 * service_times[:100].mean(), 1000 * np.mean(again)
print(f"the same 100 sentences: {before:.0f} ms before the load tests, "
      f"{after:.0f} ms after")
```

<pre class="tfs-printed" markdown="0"><code>the same 100 sentences: 55 ms before the load tests, 54 ms after</code></pre>

Скорость до и после одна и та же, значит, измеренное нами время обслуживания верно и для испытаний под нагрузкой. Везло так не всегда: в одном из прогонов, на которых писался этот урок, вышло иначе.

Пока измерялось время обслуживания, машина тратила на предложение в полтора раза больше обычного, а к испытаниям под нагрузкой снова разогналась, и предсказания вблизи предела оказались завышены в три-пять раз. Измерьте время обслуживания ещё раз после испытаний, на это уйдёт всего несколько секунд.

Нашу кривую предсказывает теория массового обслуживания, она же теория очередей, и такое предсказание хорошо иметь на руках ещё до покупки серверов. Проще всего её формулы выглядят для среднего, поэтому дальше будем сравнивать среднюю задержку.

Самая простая модель называется **очередью M/M/1** (Harchol-Balter, 2013). Запросы приходят пуассоновским потоком с частотой $$\lambda$$, сервер один, а время обслуживания распределено экспоненциально со средним $$S = 1/\mu$$.

**Загрузка** $$\rho = \lambda / \mu$$ показывает, какую долю времени сервер занят. Она обязана оставаться меньше 1, иначе очередь растёт без конца. Среднее время, которое запрос проводит в системе, и в ожидании, и на обслуживании, равно тогда

$$\mathbb{E}[T] = \frac{1}{\mu - \lambda} = \frac{S}{1 - \rho}.$$

Вся история заключена в множителе $$1/(1 - \rho)$$. При $$\rho = 0{,}5$$ запрос проводит в системе в среднем два своих времени обслуживания, при $$0{,}9$$ десять, при $$0{,}99$$ сто. Последние 10 % загрузки прибавляют к задержке больше, чем первые 90 %.

Поэтому сервисы рассчитывают с изрядным запасом: и в самый горячий час загрузка часто держится около 60–70 %. Ожидание при этом прибавляет от полутора до двух с третью времён обслуживания, и всплеск запросов не сталкивает сервис в пропасть.

Настоящее время обслуживания редко распределено экспоненциально. Приближение Кингмана сохраняет тот же множитель и вводит поправку на то, как сильно это время разбросано<sup class="cite">[<a href="#ref-7" id="cite-8" data-ref="7" aria-label="Источник 7: Kingman, J. F. C. (1961). The single server queue in heavy traffic. Proceedings of the Cambridge Philosophical Society 57(4).">7</a>]</sup>:

$$\mathbb{E}[T] \approx S + \frac{\rho}{1 - \rho} \cdot \frac{c_a^2 + c_s^2}{2} \cdot S,$$

где $$c_a$$ и $$c_s$$ — коэффициенты вариации (стандартное отклонение, делённое на среднее) для промежутков между приходами и для времени обслуживания.

У пуассоновского потока $$c_a = 1$$, и тогда приближение становится точным: это формула Поллачека–Хинчина для одного сервера с любым распределением времени обслуживания. Если и обслуживание экспоненциальное, то $$c_s = 1$$, и получается формула M/M/1. А вот что выходит у нас по пятистам измерениям:

```python
c_s = service_times.std() / service_times.mean()
print(f"coefficient of variation of the service time: {c_s:.2f}")
rows = []
for rate, times in one_at_a_time.items():
    rho = rate / mu
    kingman = service + rho / (1 - rho) * (1 + c_s**2) / 2 * service
    rows.append({"load, %": round(100 * rho), "measured mean, ms": 1000 * times.mean(),
                 "M/M/1, ms": 1000 * service / (1 - rho), "Kingman, ms": 1000 * kingman})
theory = pd.DataFrame(rows)
display(table(theory, digits=0))
```

<pre class="tfs-printed" markdown="0"><code>coefficient of variation of the service time: 0.91</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">load, %</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">measured mean, ms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">M/M/1, ms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Kingman, ms</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">72</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">75</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">74</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">96</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">122</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">150</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">142</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">189</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">200</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">188</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">532</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">300</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">279</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">311</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">601</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">552</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">439</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,201</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,098</td></tr></tbody></table></div>

Обе формулы описывают очередь в **установившемся режиме** (steady state), когда она проработала достаточно долго, чтобы забыть, с чего начинала. Наши испытания начинаются с пустой очереди, а вблизи предела очередь забывает медленно.

Сколько времени ей на это нужно, говорит время релаксации. Для M/M/1 оно равно $$S/(1 - \sqrt{\rho})^2$$ и растёт как $$1/(1 - \rho)^2$$<sup class="cite">[<a href="#ref-8" id="cite-9" data-ref="8" aria-label="Источник 8: Morse, P. M. (1955). Stochastic Properties of Waiting Lines. Operations Research 3(3). The relaxation time of a queue.">8</a>]</sup>: при нагрузке 80 % это около 90 времён обслуживания, при 90 % уже 380, а при 95 % целых 1560. Испытание, которое началось с пустой очереди и закончилось раньше, чем она установилась, покажет задержку меньше установившейся.

К тому же тридцатисекундное испытание — всего лишь одна реализация случайного процесса. Если запросы хлынут в самом начале, вырастет завал, который сервер с небольшим запасом разбирает медленно, а вместе с завалом вырастет и среднее за всё испытание.

Сильно ли такие испытания расходятся между собой, расскажет сама очередь. Один сервер, который отвечает по порядку, подчиняется **рекурсии Линдли**<sup class="cite">[<a href="#ref-9" id="cite-10" data-ref="9" aria-label="Источник 9: Lindley, D. V. (1952). The theory of queues with a single server. Proceedings of the Cambridge Philosophical Society 48(2).">9</a>]</sup>: обслуживание запроса начинается, когда он пришёл или когда закончился предыдущий, смотря что случится позже.

Воспользуемся ею дважды. Сначала в точности повторим каждое из наших испытаний. Моменты прихода возьмём те, которые в нём были, а для запроса $$k$$ возьмём время обслуживания, измеренное на предложении $$k$$, том самом, которое в этом запросе и было.

Потом двести раз разыграем испытание с новыми моментами прихода, а время обслуживания станем брать наугад из измеренных пятисот. Так мы увидим, насколько тридцатисекундные испытания при такой нагрузке отличаются друг от друга:

```python
def simulated_mean(arrivals, service_times):
    done, spent = 0.0, []
    for arrived, service_time in zip(arrivals, service_times, strict=True):
        done = max(arrived, done) + service_time  # on arrival, or when the last one ends
        spent.append(done - arrived)
    return np.mean(spent)


def simulate(arrivals):
    return simulated_mean(arrivals, rng.choice(service_times, len(arrivals)))


for load in [0.8, 0.9, 0.95]:
    print(f"relaxation time at {load:.0%} load: {service / (1 - load**0.5) ** 2:.0f} s")
rng = np.random.default_rng(SEED)
rows = []
for load, (rate, times) in zip(LOADS, one_at_a_time.items(), strict=True):
    own = arrival_times(rate, 30, seed=int(100 * load))  # the arrivals this test had
    sent = np.arange(len(own)) % len(service_times)  # request k sent sentence k
    replay = simulated_mean(own, service_times[sent])
    others = [simulate(arrival_times(rate, 30, seed=1_000 + k)) for k in range(200)]
    low, high = np.percentile(others, [10, 90])
    rows.append({"load, %": round(100 * load), "measured mean, ms": 1000 * times.mean(),
                 "replay, ms": 1000 * replay,
                 "8 in 10 tests: from": 1000 * low, "to": 1000 * high})
simulated = pd.DataFrame(rows)
display(table(simulated, digits=0))
```

<pre class="tfs-printed" markdown="0"><code>relaxation time at 80% load: 5 s
relaxation time at 90% load: 23 s
relaxation time at 95% load: 94 s</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">load, %</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">measured mean, ms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">replay, ms</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">8 in 10 tests: from</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">to</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">20</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">72</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">96</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">40</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">88</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">83</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">73</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">122</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">117</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">98</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">198</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">70</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">189</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">182</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">118</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">259</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">80</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">532</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">514</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">161</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">427</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">90</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">311</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">305</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">221</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">903</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">95</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">439</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">460</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">261</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,243</td></tr></tbody></table></div>

```python
rhos = np.linspace(0.05, 0.97, 100)
fig, ax = plt.subplots(figsize=(8, 3.8))
measured = [1000 * times.mean() for times in one_at_a_time.values()]
ax.plot(rhos, 1000 * (service + rhos / (1 - rhos) * (1 + c_s**2) / 2 * service),
        color=COLORS["att"], label="Kingman's approximation")
ax.plot(rhos, 1000 * service / (1 - rhos), color=COLORS["muted"], linestyle=(0, (3, 3)),
        label="M/M/1")
ax.vlines(LOADS, simulated["8 in 10 tests: from"], simulated["to"],
          color=COLORS["dec"], alpha=0.3, linewidth=7,
          label="8 in 10 simulated 30-second tests")
ax.plot(LOADS, simulated["replay, ms"], "x", color=COLORS["dec"], markersize=8,
        label="replay of the test")
ax.plot(LOADS, measured, "o", color=COLORS["dec"], label="measured mean")
ax.set_xlabel("utilization ρ = λ / μ")
ax.set_ylabel("mean latency, ms")
ax.set_ylim(0, 1.15 * max(max(measured), simulated["to"].max()))
ax.set_title("Latency against load, one request at a time")
ax.legend(frameon=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/08/ru/output-02.png" alt="Чем ближе нагрузка к пределу, тем больше задержка и тем сильнее расходятся испытания. Кривая Кингмана и пунктир M/M/1 почти совпадают, измеренные средние держатся их до загрузки 0,7. Бледные полосы показывают, куда попадают 8 из 10 разыгранных испытаний, и точка при 0,8 лежит выше своей полосы, а крестики, повторы каждого испытания, почти точно накрывают измеренные точки" loading="lazy">

Наше время обслуживания разбросано почти так же широко, как экспоненциальное, $$c_s = 0{,}91$$, и виноваты в этом те несколько предложений, на которых модель зацикливается. Поэтому кривые Кингмана и M/M/1 почти совпадают. До 70 % предела измеренные средние держатся рядом с ними. Выше испытания расходятся широко, это видно по полосам, а точка при 80 % не попала даже в свою полосу.

Вопрос решают повторы. Возьмите моменты прихода из каждого испытания и время обслуживания, измеренное для каждого отправленного предложения, и десяток строк арифметики, в которых никакого сервера нет, воспроизведёт все измеренные средние с точностью до 7 %. Выбившаяся из ряда точка при 80 % послушно ложится на место вместе со всеми.

В том испытании между 18-й и 21-й секундой запросы хлынули толпой, на четверть больше, чем сервер способен обслужить, а с ними пришли два предложения из числа самых медленных, и среди них тот самый зациклившийся Дарвин. Очередь, которую они создали, разбиралась почти до конца испытания.

При 90 % те же два предложения пришли как раз перед затишьем, и через три секунды от их очереди не осталось и следа. Выходит, наш сервер — обыкновенная очередь, ничего сверх того в нём нет, а тридцатисекундное испытание похоже на один-единственный бросок костей.

Отсюда два практических правила. Примерно до 70 % предела хватает и короткого испытания. У самого предела одно испытание может показать почти что угодно: при 95 % восемь тридцатисекундных испытаний из десяти попадают в промежуток от четверти установившегося среднего по формуле Кингмана до значения чуть выше него.

Потому-то измеренная точка при 95 % и лежит так далеко под кривой. Тридцать секунд — это треть здешнего времени релаксации, равного 94 секундам, и испытание, начатое с пустой очереди, не успевает добраться до установившегося режима. Вблизи предела испытывайте долго или много раз и только потом верьте числу.

## 8. Динамический батчинг
{: id="8-dynamic-batching"}

Раздел 5 показал, что батч из шестнадцати предложений стоит лишь в несколько раз дороже одного. А запросы, которые ждут в очереди, — уже готовый батч. Батчеру из раздела 6 остаётся взять вместе первый запрос и всё, что подойдёт за несколько миллисекунд, и перевести разом.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/08/ru/batching-light.png" width="760" alt="С динамическим батчингом очередь разбирается за несколько батчей. Если отвечать по одному, каждый запрос ждёт всех, кто пришёл раньше него. С батчингом запросы, которые приходят, пока переводится один батч, вместе попадают в следующий, и батчей нужно гораздо меньше, чем отдельных переводов" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/08/ru/batching-dark.png" width="760" alt="С динамическим батчингом очередь разбирается за несколько батчей. Если отвечать по одному, каждый запрос ждёт всех, кто пришёл раньше него. С батчингом запросы, которые приходят, пока переводится один батч, вместе попадают в следующий, и батчей нужно гораздо меньше, чем отдельных переводов" loading="lazy">

Платит за это первый запрос батча: даже свободный сервер заставит его подождать, хотя и не дольше `max_wait`. Зато под нагрузкой много запросов переводятся по цене нескольких.

Раздел 5 даёт и прогноз. Там батчи по шестнадцать предложений подняли пропускную способность примерно вчетверо.

У сервера выйдет хуже: в батч попадает всё, что пришло, короткие предложения вперемешку с длинными, и каждый запрос ждёт самого длинного. Разумно рассчитывать, что предел окажется в два-четыре раза выше прежнего.

Вот тот же сервер с батчами до шестнадцати, при тех же нагрузках и с теми же моментами прихода, а ещё при нагрузках, которых раньше он бы не вынес:

```python
server.terminate()
server.wait()
server = start_server(8002, max_batch=16, max_wait_ms=5)
URL = "http://127.0.0.1:8002/translate"
batched = {}
for load in LOADS + [1.5, 2, 2.5, 3]:
    rate = load * mu
    batched[rate] = await load_test(URL, rate, 30, traffic, seed=int(100 * load))
    p50, p90 = np.percentile(batched[rate], [50, 90]) * 1000
    print(f"{rate:5.1f} requests/s, {load:.0%} of the capacity one at a time: "
          f"p50 {p50:6.0f} ms, p90 {p90:6.0f} ms")
```

<pre class="tfs-printed" markdown="0"><code>  3.3 requests/s, 20% of the capacity one at a time: p50     61 ms, p90    131 ms
  6.7 requests/s, 40% of the capacity one at a time: p50     69 ms, p90    138 ms
 10.0 requests/s, 60% of the capacity one at a time: p50     77 ms, p90    164 ms
 11.7 requests/s, 70% of the capacity one at a time: p50     88 ms, p90    216 ms
 13.3 requests/s, 80% of the capacity one at a time: p50    103 ms, p90    310 ms
 15.0 requests/s, 90% of the capacity one at a time: p50    104 ms, p90    279 ms
 15.8 requests/s, 95% of the capacity one at a time: p50    104 ms, p90    228 ms
 25.0 requests/s, 150% of the capacity one at a time: p50    162 ms, p90    439 ms
 33.3 requests/s, 200% of the capacity one at a time: p50    265 ms, p90    867 ms
 41.6 requests/s, 250% of the capacity one at a time: p50    573 ms, p90   1449 ms
 50.0 requests/s, 300% of the capacity one at a time: p50   1392 ms, p90   2948 ms</code></pre>

```python
fig, ax = plt.subplots(figsize=(8, 3.8))
for runs, colour, name in [(one_at_a_time, COLORS["dec"], "one at a time"),
                           (batched, COLORS["enc"], "dynamic batching, up to 16")]:
    rates = list(runs)
    p50 = [1000 * np.percentile(runs[rate], 50) for rate in rates]
    p90 = [1000 * np.percentile(runs[rate], 90) for rate in rates]
    ax.plot(rates, p50, "o-", color=colour, label=f"{name}: median")
    ax.plot(rates, p90, "o--", color=colour, alpha=0.6, label=f"{name}: 90th percentile")
ax.axvline(mu, color=COLORS["muted"], linewidth=1, linestyle=(0, (3, 3)))
ax.text(mu, ax.get_ylim()[1] * 0.92, " capacity one at a time", color=COLORS["muted"],
        fontsize=9)
ax.set_yscale("log")
ax.set_xlabel("requests per second")
ax.set_ylabel("latency, ms (log scale)")
ax.set_title("The same server, without and with dynamic batching")
ax.legend(frameon=False, fontsize=8)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/08/ru/output-03.png" alt="С динамическим батчингом сервер выносит нагрузки далеко за прежним пределом. По одному запросу (малиновые линии) он доходит почти до пунктира, который отмечает этот предел, и задержка взлетает; с батчами до 16 (бирюзовые линии) испытания продолжаются до 50 запросов в секунду, и медиана поднимается за 1000 мс только в последнем. Сплошными линиями показана медиана, штриховыми 90-й процентиль, шкала задержки логарифмическая" loading="lazy">

Там, где сервер справлялся и раньше, батчинг мало что меняет при слабой нагрузке и очень многое вблизи предела.

При 20 % прежнего предела оба сервера отвечают одинаково, разве что с батчингом на пару миллисекунд медленнее, и это цена `max_wait`. При 95 % медиана падает с 366 мс до 104, а 90-й процентиль с 874 мс до 228.

Берётся сервер теперь и за нагрузки, которые прежде были ему не по силам. При полутора прежних пределах медиана равна 162 мс, при двух — 265 мс. При двух с половиной задержка ползёт вверх, а при трёх очередь растёт всё время, пока длится испытание.

<p class="takeaway" markdown="1">Предел отодвинулся примерно в два с половиной раза. В прогноз это укладывается, а до четырёх раз из раздела 5 не дотягивает, потому что батч ждёт самого длинного своего предложения.</p>

Осталось выбрать две настройки, и измерения выше подсказывают как. `max_wait` прибавляется к задержке, когда сервер простаивает, а под нагрузкой почти незаметен, потому что очередь успевает наполнить батч, пока модель работает. Пусть он составляет малую долю времени обслуживания.

`max_batch` лучше поставить там, где в разделе 5 пропускная способность перестала расти. Дальше более крупный батч почти ничего к ней не прибавляет, зато каждому запросу приходится ждать весь батч целиком.

<div class="callout" markdown="1">
<p class="callout-label">На практике</p>

Одного этот сервер не умеет: отказывать. Его очередь ничем не ограничена, поэтому за пределом задержка растёт, пока длится перегрузка, и последние точки на графике говорят скорее о длине испытания, чем о сервере. Рабочий сервис ограничивает свою очередь, а на запросы, которые принять не может, отвечает кодом 503, «зайдите позже».
</div>

Серверы больших языковых моделей идут дальше по тому же пути. На один запрос LLM порождает сотни токенов, и если дожидаться, пока закончится весь батч, короткие ответы застрянут за длинными. Поэтому vLLM и его предшественники собирают батчи на уровне отдельных шагов декодирования: законченная последовательность покидает батч сразу после своего последнего токена, а на следующем шаге в него входит новая<sup class="cite">[<a href="#ref-10" id="cite-11" data-ref="10" aria-label="Источник 10: Yu, G.-I. et al. (2022). Orca: A Distributed Serving System for Transformer-Based Generative Models. OSDI. Iteration-level scheduling.">10</a>, <a href="#ref-11" id="cite-12" data-ref="11" aria-label="Источник 11: Kwon, W. et al. (2023). Efficient Memory Management for Large Language Model Serving with PagedAttention. SOSP. vLLM.">11</a>]</sup>.

Наши предложения коротки, и батчи из целых запросов для них в самый раз.

## 9. Страница на Gradio
{: id="9-a-gradio-page"}

API рассчитан на программы, а людям удобнее страница с полем для текста. [Gradio](https://www.gradio.app/docs) строит такую из нескольких строк кода, причём жить она может в том же приложении FastAPI, и тогда у страницы и API общая модель и общая очередь:

```python
%%writefile perevod/src/perevod/demo.py
import gradio as gr

EXAMPLES = ["My brother lives in a small town by the sea.",
            "Every morning I drink tea and read the news.",
            "The cat is sleeping on the windowsill.", "Tom is afraid of the dark."]
ABOUT = """# perevod
English to Russian with a small Transformer built from scratch in the course
[Transformers: from scratch to production][course]. It was trained on short everyday
sentences; its [model card][card] says where it fails.

[course]: https://github.com/mlsamurai/transformers-from-scratch
[card]: https://huggingface.co/xmarva/perevod-en-ru"""


def build_demo(app):
    async def translate(text):
        return await app.state.batcher.translate(text)  # through the same queue as the API

    with gr.Blocks(title="perevod") as demo:
        gr.Markdown(ABOUT)
        source = gr.Textbox(label="English", lines=3)
        target = gr.Textbox(label="Russian", lines=3)
        button = gr.Button("Translate", variant="primary")
        # no limit: Gradio would otherwise send its visitors one at a time
        button.click(translate, source, target, concurrency_limit=None)
        gr.Examples(EXAMPLES, source)
    return demo
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/src/perevod/demo.py</code></pre>

Страница переводит через `app.state.batcher`, поэтому люди на странице и программы, которые вызывают API, стоят в одной очереди и попадают в одни и те же батчи.

Держится это равноправие на одном аргументе. Gradio пропускает нажатия кнопок на странице через собственную очередь, по умолчанию по одному, а с `concurrency_limit=None` отдаёт их все сразу нашей.

Gradio тянет за собой много чужого кода, поэтому вынесен в отдельный набор зависимостей, `demo`, а страницу включает только ключ `--demo`. Вот как она выглядит:

<img class="tfs-figure" src="/assets/posts/tfs/08/gradio.png" width="700" alt="Страница perevod на Gradio. На ней короткое описание со ссылками на курс и карточку модели, поле с английским предложением «My brother lives in a small town by the sea.», под ним поле с русским «Мой брат живёт в маленьком городке у моря.», кнопка Translate и четыре предложения для примера" loading="lazy">

```python
server.terminate()
server.wait()
!{sys.executable} -m pip install -q -e "./perevod[demo]"
server = start_server(8003, max_batch=16, demo=True)
page = httpx.get("http://127.0.0.1:8003/")
answer = httpx.post("http://127.0.0.1:8003/translate", json={"text": "Do you dream?"})
server.terminate()
server.wait()
print("the page:", page.status_code, "| the API:", answer.json())
```

<pre class="tfs-printed" markdown="0"><code>  Installing build dependencies ... done
  Checking if build backend supports build_editable ... done
  Getting requirements to build editable ... done
  Installing backend dependencies ... done
  Preparing editable metadata (pyproject.toml) ... done
  Building editable for perevod (pyproject.toml) ... done
ERROR: pip&#x27;s dependency resolver does not currently take into account all the packages that are installed. This behaviour is the source of the following dependency conflicts.
dopamine-rl 4.1.2 requires gym&lt;=0.25.2, but you have gym 0.26.2 which is incompatible.
the page: 200 | the API: {&#x27;translation&#x27;: &#x27;Ты видишь сны?&#x27;}</code></pre>

Отвечают и страница, и API. В Kaggle pip печатает ещё и ошибку о `dopamine-rl` и `gym`, двух пакетах из окружения самого Kaggle, которые не ладят между собой. К нашим эта ссора отношения не имеет.

## 10. Тесты и выпуск 0.2.0
{: id="10-tests-and-the-release-of-020"}

Сервер получает собственные тесты, на крошечной модели седьмого урока. Само приложение работает прямо в процессе pytest: `TestClient` из FastAPI вызывает его без сети и выполняет его lifespan, так что батчер там настоящий.

Важнее всех последний тест: каждый запрос, попавший в общий батч, обязан получить обратно свой собственный перевод. Это баг седьмого урока «переводы возвращаются не в том порядке», только этажом выше: здесь запрос A получил бы перевод запроса B.

`TestClient` отправляет один запрос и ждёт ответа, поэтому двух запросов в один батч ему не собрать. Последний тест обходится без него и отправляет все четыре сразу, из асинхронного клиента HTTPX.

Через `ASGITransport` HTTPX вызывает приложение напрямую, без uvicorn и без сети, но lifespan при этом не выполняется, поэтому тест входит в него сам, а `asyncio.run` даёт тесту собственный цикл событий. В конце проверяется, что батчер действительно видел один батч из четырёх запросов.

```python
%%writefile perevod/tests/test_server.py
import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from perevod.server import create_app


@pytest.fixture
def client(tiny_dir):
    app = create_app(str(tiny_dir), max_wait=0.05)
    with TestClient(app) as client:  # entering it runs the lifespan: model and batcher
        yield client


def test_the_health_check(client):
    assert client.get("/health").json()["status"] == "ok"


def test_the_api_translates_like_the_package(client, translator, pairs):
    english = next(iter(pairs))
    response = client.post("/translate", json={"text": english})
    assert response.json() == {"translation": translator.translate(english)}


def test_a_text_too_long_is_refused(client):
    assert client.post("/translate", json={"text": "tom " * 2000}).status_code == 422


def test_requests_in_one_batch_get_their_own_translations(tiny_dir, pairs):
    app = create_app(str(tiny_dir), max_wait=0.2)

    async def ask_all():
        async with app.router.lifespan_context(app):  # the model and the batcher
            transport = httpx.ASGITransport(app=app)
            base_url = "http://perevod"
            async with httpx.AsyncClient(transport=transport, base_url=base_url) as client:
                requests = []
                for english in pairs:
                    requests.append(client.post("/translate", json={"text": english}))
                return await asyncio.gather(*requests)

    responses = asyncio.run(ask_all())
    assert app.state.batcher.batch_sizes == [len(pairs)]  # one batch for all of them
    for response, russian in zip(responses, pairs.values(), strict=True):
        assert response.json()["translation"] == russian
```

<pre class="tfs-printed" markdown="0"><code>Writing perevod/tests/test_server.py</code></pre>

Перечитывая ради этого выпуска седьмой урок, я нашла в его тестах две бреши. В 0.2.0 они закрыты.

Среди багов, подсаженных на седьмом уроке, был невыключенный дропаут, и мы проверяли, какие тесты его заметят. Заметил его в числе прочих и тест, по которому одинаковый вход обязан давать одинаковый перевод.

Потом раздел 11 того же урока заставил крошечную модель выучить четыре пары наизусть, и она стала так уверена в себе, что невыключенный дропаут сбивает её лишь иногда. Теперь тот тест ловит баг, только если два перевода одного предложения случайно разошлись. В прогоне седьмого урока они совпали, и, судя по второй его решётке, этот тест баг пропустил.

Так тест, который сравнивает ответы, может растерять силу, когда меняется модель, а прямой проверке это не грозит. Вот файл с ещё одним тестом в конце:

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


def test_the_translator_switches_dropout_off(translator):
    assert not translator.model.training
```

<pre class="tfs-printed" markdown="0"><code>Overwriting perevod/tests/test_translator.py</code></pre>

Вторая брешь нашлась в CI. Задание с wheel запускало только `perevod --version`, а эта команда благодаря лёгкому `import perevod` из седьмого урока не загружает ни PyTorch, ни код модели. Wheel, в котором забыли `decoding.py`, такую проверку прошёл бы без единого замечания.

Теперь это задание ставит wheel вместе с набором зависимостей для тестов и прогоняет на нём быстрые тесты из папки, которая лежит вне исходников. А задание, которое проверяет качество, запускается в ту же минуту, как кто-нибудь поставит на пулл-реквест метку `model`, и следующего пуша не дожидается:

```python
write(".github/workflows/perevod.yml", """
name: perevod

on:
  push:
    branches: [main]
    paths: ["perevod/**", ".github/workflows/perevod.yml"]
  pull_request:
    types: [opened, synchronize, reopened, labeled]  # labeled: see the quality job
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
      - run: pip install "$(ls dist/*.whl)[test]"
      - name: The installed command works outside the source tree
        working-directory: /tmp
        run: perevod --version
      - name: The fast tests pass against the installed wheel, outside the source tree
        working-directory: /tmp
        run: pytest -q -p no:cacheprovider -m "not slow" "$GITHUB_WORKSPACE/perevod/tests"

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

```python
!{sys.executable} -m pip install -q -e "./perevod[test,serve]"
!cd perevod && {sys.executable} -m pytest -q -p no:cacheprovider --color=no
```

<pre class="tfs-printed" markdown="0"><code>  Installing build dependencies ... done
  Checking if build backend supports build_editable ... done
  Getting requirements to build editable ... done
  Installing backend dependencies ... done
  Preparing editable metadata (pyproject.toml) ... done
  Building editable for perevod (pyproject.toml) ... done
..........................                                               [100%]
26 passed in 12.65s
</code></pre>

Прошли все, и медленные тоже. Выпуск опирается на эталонный тест седьмого урока: лучевой поиск с кэшем, новый шаг декодирования и перестановка строк кэша выдают на двенадцати эталонных предложениях ровно то же, что выдавал 0.1.0. Порог в тесте chrF остался прежним, а раздел 3 сличил слово в слово ещё 530 предложений.

По правилам седьмого урока 0.2.0 — **минорная** версия. В ней есть новое (сервер, страница, скорость) и нет ничего, что изменило бы перевод или сломало вызов, который работал в 0.1.0.

Выпуск состоит из коммита и тега `perevod-v0.2.0` в репозитории курса. На своём компьютере его ставят и запускают так (на Linux без видеокарты добавьте к первой команде `--extra-index-url https://download.pytorch.org/whl/cpu`, иначе pip вместе с PyTorch скачает гигабайты библиотек CUDA):

```bash
pip install "perevod[demo] @ git+https://github.com/mlsamurai/transformers-from-scratch@perevod-v0.2.0#subdirectory=perevod" "tokenizers<1"
perevod-server --port 8000 --demo
```

Приписка `tokenizers<1` нужна потому, что 0.2.0 вышла раньше, чем `tokenizers` 1.0, где методы, на которых держится perevod, переехали в другой класс. Без неё pip возьмёт самую свежую библиотеку, сервер бодро запустится и на каждую просьбу о переводе ответит ошибкой 500.

Потом откройте в браузере страницу http://127.0.0.1:8000 или описание API http://127.0.0.1:8000/docs, а можно спросить и прямо из терминала:

```bash
curl -X POST http://127.0.0.1:8000/translate -H "Content-Type: application/json" -d '{"text": "Hello!"}'
```

## 11. Как испытать свою модель
{: id="11-the-same-for-your-own-model"}

Ничто в этом способе не привязано к perevod. Первым делом измерьте время обслуживания: отправляйте запросы по одному, вплотную друг за другом, на таких же входах, какие шлют ваши пользователи. Отсюда получится предел, $$\mu = 1/S$$.

Потом проведите испытания с открытым потоком запросов при разных нагрузках, от пятой доли $$\mu$$ почти до самого предела. Функции `arrival_times` и `load_test` из этого урока подходят для любого адреса HTTP.

Вблизи предела держите каждую нагрузку много времён релаксации, то есть минуты вместо секунд, отбросьте начало, пока очередь набирается, и вместе с задержками считайте ошибки. Смотрите на медиану и 90-й процентиль, а на 99-й только тогда, когда запросов тысячи.

Затем нанесите средние на график рядом с кривой Кингмана. Если они лягут на неё, вы понимаете свой сервер и можете предсказать, что с ним станет, когда запросов прибавится.

Если не лягут, дело не только в очереди: какой-то другой процесс отнимает у сервера процессор или время обслуживания измерено не на тех входах. На самый горячий час закладывайте 60–70 % предела, а если этого не хватает, собирайте батчи и измеряйте заново.

## Источники
{: id="references"}

1. {:#ref-1} Linden, G. (2006). [Make Data Useful](https://glinden.blogspot.com/2006/12/slides-from-my-talk-at-stanford.html), выступление в Стэнфорде. *Слайд про 100 мс у Amazon и 500 мс у Google.* <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Brutlag, J. (2009). [Speed Matters for Google Web Search](https://services.google.com/fh/files/blogs/google_delayexp.pdf). Google. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Dean, J., Barroso, L. A. (2013). [The Tail at Scale](https://doi.org/10.1145/2408776.2408794). Communications of the ACM 56(2). <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} PyTorch: [динамическое квантование](https://docs.pytorch.org/docs/stable/generated/torch.ao.quantization.quantize_dynamic.html), [потоки на процессоре](https://docs.pytorch.org/docs/2.8/notes/cpu_threading_torchscript_inference.html). <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} [NVIDIA Triton: динамический батчинг](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/batcher.html). <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Tene, G. (2013). [Coordinated Omission](https://groups.google.com/g/mechanical-sympathy/c/icNZJejUHfE/m/BfDekfBEs_sJ), в рассылке mechanical-sympathy; и выступление [How NOT to Measure Latency](https://www.youtube.com/watch?v=lJ8ydIuPFeU) (2015). <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} Kingman, J. F. C. (1961). [The single server queue in heavy traffic](https://doi.org/10.1017/S0305004100036094). Proceedings of the Cambridge Philosophical Society 57(4). <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Morse, P. M. (1955). [Stochastic Properties of Waiting Lines](https://doi.org/10.1287/opre.3.3.255). Operations Research 3(3). *Время релаксации очереди.* <a class="ref-back" href="#cite-9" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Lindley, D. V. (1952). [The theory of queues with a single server](https://doi.org/10.1017/S0305004100027638). Proceedings of the Cambridge Philosophical Society 48(2). <a class="ref-back" href="#cite-10" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} Yu, G.-I. et al. (2022). [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu). OSDI. *Батчи на уровне отдельных шагов.* <a class="ref-back" href="#cite-11" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} Kwon, W. et al. (2023). [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180). SOSP. *vLLM.* <a class="ref-back" href="#cite-12" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Генераторы нагрузки с открытым потоком запросов: [wrk2](https://github.com/giltene/wrk2); k6, [открытая и закрытая модели нагрузки](https://grafana.com/docs/k6/latest/using-k6/scenarios/concepts/open-vs-closed/).
13. {:#ref-13} Harchol-Balter, M. (2013). *Performance Modeling and Design of Computer Systems: Queueing Theory in Action*. Cambridge University Press. *Очередь M/M/1.*
14. {:#ref-14} [FastAPI](https://fastapi.tiangolo.com), [Uvicorn](https://www.uvicorn.org), [Gradio](https://www.gradio.app/docs), [HTTPX](https://www.python-httpx.org).
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformers-from-scratch-07-package/">← Урок 7. Как превратить ноутбук в пакет Python</a> <a href="/blog/2026/transformers-from-scratch-09-docker/">Урок 9. Образ Docker, который запустится и через год →</a></p>

{% endraw %}
