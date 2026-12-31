---
layout: post
lang: ru
permalink: /ru/blog/2026/transformers-from-scratch-01-tokenization/
title: "Токенизация и BPE с нуля"
date: 2025-06-19 10:00:00
last_updated: 2026-11-02
description: "Языковая модель получает вместо букв номера токенов, поэтому и ошибалась, считая r в слове strawberry. Сами пишем BPE, который делит текст на токены"
tags: [transformers-from-scratch, tokenization, bpe, nlp, llm]
categories: machine-learning
thumbnail: /assets/posts/tfs/01/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/tfs/01/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc:
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Трансформеры с нуля до продакшена</strong> · урок 1 из 10 · <a href="/teaching/transformers-from-scratch/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformers-from-scratch-01-tokenization">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformers-from-scratch/blob/main/notebooks/colab/01_tokenization.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformers-from-scratch">код на GitHub</a></p>

Был один вопрос, на котором чат-боты раз за разом ошибались: *сколько букв r в слове strawberry?* Неужели модель не умеет считать до трёх?

Дело в другом: букв ей никто не показывал. Вот что получает GPT-4o, когда вы задаёте этот вопрос по-английски:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/01/ru/hero-light.png" width="760" alt="Вопрос о буквах доходит до GPT-4o уже без букв. Восемь токенов, под каждым целый номер, и слово « strawberry» вместе с пробелом впереди уместилось в один токен с номером 101830" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/01/ru/hero-dark.png" width="760" alt="Вопрос о буквах доходит до GPT-4o уже без букв. Восемь токенов, под каждым целый номер, и слово « strawberry» вместе с пробелом впереди уместилось в один токен с номером 101830" loading="lazy">

Восемь целых чисел, и всё. Каждое из них — номер *токена*, кусочка текста из заранее составленного списка. Какие буквы внутри кусочка, модель узнаёт только косвенно: из редких мест в обучающих текстах, где кто-нибудь написал слово по буквам.

Текст в числа превращает *токенизатор*. Его строят раньше самой модели, на огромном количестве текстов, и потом уже не меняют. От него зависит, сколько стоит запрос, с какими языками модель хорошо справится и сможет ли она, например, посчитать буквы.

На этом курсе мы соберём *трансформер*, нейросеть того же рода, что и внутри GPT, и научим его переводить с английского на русский. Начнём с токенизатора, без него трансформер не сможет ни читать, ни писать. Русский здесь очень кстати. Токенизаторы, которые строили в основном на английских текстах, справляются с ним плохо, и хорошо видно почему.

**Что мы сделаем**

1. Посмотрим, как делят текст токенизаторы GPT-2, GPT-4, Llama 3, DeepSeek-V3 и GPT-4o.
2. Подготовим англо-русский корпус, то есть набор предложений с переводами, и разделим его на обучающие, валидационные и тестовые данные без утечек.
3. С нуля напишем BPE (byte-pair encoding, попарное слияние байтов). На этом алгоритме построены все эти токенизаторы.
4. Обучим токенизатор курса с помощью библиотеки `tokenizers` от Hugging Face и сравним его с токенизатором GPT-4o.

**Что понадобится**: Python и немного pandas. Видеокарта не нужна. Ноутбук Jupyter с кодом урока выполняется минут за десять на бесплатной машине Kaggle или Colab.

## Подготовка {#setup}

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
import collections
import csv
import json
import os
import re
import time
import unicodedata

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import load_dataset
from tokenizers import Regex, Tokenizer, decoders, models, normalizers
from tokenizers import pre_tokenizers, trainers
```

## 1. Как устроены токенизаторы настоящих моделей
{: id="1-inside-the-tokenizers-of-real-models"}

Токенизатор GPT-4o можно скачать и посмотреть, что у него внутри. Сама OpenAI держит его в библиотеке `tiktoken`, а на Hugging Face Hub, сайте с моделями и данными, есть его копия `Xenova/gpt-4o` для библиотеки `tokenizers`. Этой библиотекой мы будем пользоваться весь курс, а токены получаются те же самые.

Скачивается один JSON-файл примерно на 10 МБ, в нём и правила, и словарь. Дадим токенизатору вопрос о клубнике и напечатаем номера токенов:

```python
gpt4o = Tokenizer.from_pretrained("Xenova/gpt-4o")

question = "How many r's are in strawberry?"
print(gpt4o.encode(question).ids)
```

<pre class="tfs-printed" markdown="0"><code>[5299, 1991, 428, 885, 553, 306, 101830, 30]</code></pre>

Числа те же, что и на картинке. Обратно в текст их превращает `decode`.

Какой кусочек стоит за каждым номером? Функция ниже раскодирует номера по одному. Дадим ей одно слово, написанное пятью способами:

```python
def show_tokens(tokenizer, texts):
    rows, row_ids = [], []
    for text in texts:
        # add_special_tokens=False: some tokenizers (Llama's) add a "start of text" token
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        rows.append([tokenizer.decode([token_id]) for token_id in ids])
        row_ids.append(ids)
    token_chips(rows, ids=row_ids, labels=[repr(text) for text in texts])
    plt.show()


spellings = ["strawberry", " strawberry", " Strawberry", " STRAWBERRY", " strawberries"]
show_tokens(gpt4o, spellings)
```

<img class="tfs-output" src="/assets/posts/tfs/01/output-01.png" alt="Пять написаний слова strawberry, и под каждым токеном GPT-4o его номер" loading="lazy">

Значок `␣` — это пробел внутри токена. В середине предложения перед словом стоит пробел, и слово вместе с ним помещается в один токен. В самом начале сообщения пробела нет, и слово делится на три токена: `st`, `raw` и `berry`. У слова с заглавной буквы свой номер, у множественного числа свой. А если набрать всё заглавными, выйдет целых четыре куска.

Ни один номер в этих пяти рядах не повторился. По числам совсем не видно, что слово всё время одно и то же, и модель узнаёт об этом только по тому, как токены употребляют в текстах. А пробел присоединяют к следующему слову ради экономии, иначе на каждое слово уходило бы на токен больше.

### Одно предложение на двух языках {#the-same-sentence-in-two-languages}

Когда вы обращаетесь к модели через API, вы платите за токены. В токенах измеряют и скорость генерации, и длину контекста, то есть сколько текста модель видит сразу. Одинаково ли стоит одна и та же мысль на разных языках? Возьмём английское предложение и его русский перевод:

> The researcher said she was exhausted.
>
> Исследовательница сказала, что вымоталась.

Посчитаем, сколько в них токенов у пяти моделей, которые вышли с 2019 по 2024 год. (Meta пускает в свои репозитории только после регистрации, поэтому токенизатор Llama 3 мы возьмём из открытой копии Llama 3.2, он у этих версий общий.)

```python
LLM_TOKENIZERS = {
    "GPT-2 (2019)": "openai-community/gpt2",
    "GPT-4 (2023)": "Xenova/gpt-4",
    "Llama 3 (2024)": "unsloth/Llama-3.2-1B",
    "DeepSeek-V3 (2024)": "deepseek-ai/DeepSeek-V3",
    "GPT-4o (2024)": "Xenova/gpt-4o",
}

llm_tokenizers = {}
for name, repo in LLM_TOKENIZERS.items():
    llm_tokenizers[name] = Tokenizer.from_pretrained(repo)

EN_EXAMPLE = "The researcher said she was exhausted."
RU_EXAMPLE = "Исследовательница сказала, что вымоталась."


def count_tokens(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


rows = []
for name, tokenizer in llm_tokenizers.items():
    rows.append(
        {
            "model": name,
            "vocabulary": tokenizer.get_vocab_size(),
            "English": count_tokens(tokenizer, EN_EXAMPLE),
            "Russian": count_tokens(tokenizer, RU_EXAMPLE),
        }
    )
example_counts = pd.DataFrame(rows)
table(example_counts)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">model</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">vocabulary</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Russian</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">GPT-2 (2019)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">50,257</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">46</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">GPT-4 (2023)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100,263</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">19</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Llama 3 (2024)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128,256</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DeepSeek-V3 (2024)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">128,815</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">14</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">GPT-4o (2024)</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">200,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11</td></tr></tbody></table></div>

В столбце `vocabulary` размер словаря, то есть сколько всего разных токенов есть у токенизатора. В двух последних число токенов в каждом предложении. Покажем их и на графике. Английский на всех графиках курса бирюзовый, а русский малиновый:

```python
def plot_token_counts(counts, title):
    fig, ax = plt.subplots(figsize=(6.4, 0.9 + 0.6 * len(counts)))
    rows = np.arange(len(counts))
    bar = 0.38
    english = ax.barh(rows - 0.2, counts.English, bar, color=COLORS["enc"], label="English")
    russian = ax.barh(rows + 0.2, counts.Russian, bar, color=COLORS["dec"], label="Russian")
    ax.bar_label(english, fmt="{:.3g}", padding=4, fontsize=9, color=COLORS["muted"])
    ax.bar_label(russian, fmt="{:.3g}", padding=4, fontsize=9, color=COLORS["muted"])

    labels = []
    for model, vocabulary in zip(counts.model, counts.vocabulary):
        labels.append(f"{model} · {vocabulary // 1000}k")
    ax.set_yticks(rows, labels)
    ax.invert_yaxis()  # the first model on top

    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.set_xlabel("tokens")
    ax.set_title(title)
    ax.legend(loc="lower right")
    plt.show()


plot_token_counts(example_counts, "One sentence, two languages, five tokenizers")
```

<img class="tfs-output" src="/assets/posts/tfs/01/ru/output-02.png" alt="У всех пяти токенизаторов русское предложение занимает больше токенов, чем английское." loading="lazy">

Английскому предложению везде хватает 7 токенов. А русское у GPT-2 занимает 46, у GPT-4o уже 11. Словари за это время выросли с пятидесяти тысяч кусочков до двухсот, и в них поместилось больше частых кусочков из разных языков. Разница сократилась, но никуда не делась.

У неё даже есть название, *налог на токены* (token tax). [Петров с соавторами (2023)](https://arxiv.org/abs/2305.15425) посчитали его для сотен языков. Один и тот же текст на другом языке может занять до 15 раз больше токенов, чем на английском. И платить за него придётся во столько же раз больше.

Но откуда у GPT-2 целых 46 токенов? Посмотрим на первое русское слово:

```python
show_tokens(llm_tokenizers["GPT-2 (2019)"], ["Исследовательница"])
```

<img class="tfs-output" src="/assets/posts/tfs/01/output-03.png" alt="GPT-2 делит слово «Исследовательница» почти по буквам, а некоторые буквы ещё и пополам." loading="lazy">

Видите значки `�`? Это половинки букв, сами по себе они не читаются. GPT-2 делит на куски *байты*, а русская буква в кодировке UTF-8 занимает два байта.

Какие байты соединять в куски подлиннее, токенизатор GPT-2 узнал по текстам из интернета. Страницы не на английском OpenAI оттуда намеренно убрала. Поэтому русские байты у него редко соединяются во что-нибудь длиннее буквы.

GPT-4o тоже работает с байтами, но в её 200 000 кусочков поместились и русские буквы, и слоги, и целые слова. Возьмём слово из нашего предложения и ещё одно:

```python
show_tokens(gpt4o, [" вымоталась", " недопонимание"])
```

<img class="tfs-output" src="/assets/posts/tfs/01/output-04.png" alt="У GPT-4o на «вымоталась» уходит три токена, на «недопонимание» пять" loading="lazy">

Мы бы разделили второе слово на приставку `недо`, основу `понима` и `ние`, которое делает из глагола существительное. У GPT-4o четыре границы, и ни одна не попала куда надо. О частях слова токенизатор ничего не знает. Он знает только, какие куски часто встречались в текстах, на которых его построили.

Для переводчика мы построим свой токенизатор, на английских и русских предложениях. Вот как он будет превращать текст в числа:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/01/ru/pipeline-light.png" width="760" alt="Как текст превращается в числа. Сырой текст нормализуют и разбивают на слова, BPE сливает буквы в кусочки слов, а кусочки заменяют целыми номерами, их и получает модель." loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/01/ru/pipeline-dark.png" width="760" alt="Как текст превращается в числа. Сырой текст нормализуют и разбивают на слова, BPE сливает буквы в кусочки слов, а кусочки заменяют целыми номерами, их и получает модель." loading="lazy">

Первым идёт шаг, который называется *нормализация*. Она приводит текст к единому виду: одинаковые кавычки, одинаковые пробелы. Пять готовых токенизаторов её пропускают и берут текст как есть, а нам она понадобится. Но сначала нужны тексты, на которых токенизатор будет учиться.

## 2. Данные для обучения и проверки
{: id="2-the-data"}

Предложения возьмём из [Tatoeba](https://tatoeba.org). По-японски это значит «например». Собирать предложения с переводами начала в 2006 году Транг Хо, и с тех пор коллекцию пополняют добровольцы. Предложения там короткие и житейские, маленькому переводчику как раз по силам.

Нам понадобятся два набора. На *обучающих данных* модель учится, это англо-русские пары, которые подготовил проект sentence-transformers. На *тестовых* её потом проверяют. Их возьмём из открытого теста [Tatoeba Translation Challenge](https://arxiv.org/abs/2010.06354) (Tiedemann, 2020), на нём в [четвёртом уроке](/blog/2026/transformers-from-scratch-04-evaluation/) мы сравним нашу модель с опубликованными переводчиками.

Обе загрузки привязаны к точной версии. Если авторы что-то поменяют, числа в ноутбуке останутся прежними.

```python
TRAIN_REVISION = "cec1343ab5a7a8befe99af4a2d0ca847b6c84743"

dataset = load_dataset(
    "sentence-transformers/parallel-sentences-tatoeba",
    "en-ru",
    split="train",
    revision=TRAIN_REVISION,
)
train_raw = dataset.to_pandas()
train_raw = train_raw.rename(columns={"english": "en", "non_english": "ru"})
```

Тестовые данные лежат в обычном текстовом файле. В каждой строке четыре поля: коды двух языков, английское предложение и его русский перевод. Прочитаем файл, напечатаем размеры обоих наборов и шесть случайных обучающих пар:

```python
TEST_URL = (
    "https://raw.githubusercontent.com/Helsinki-NLP/Tatoeba-Challenge/"
    "5509af44a74016748c26f41ab164b64f48445f3f/data/test/eng-rus/test.txt"
)

test_raw = pd.read_csv(
    TEST_URL,
    sep="\t",
    names=["src_lang", "tgt_lang", "en", "ru"],
    quoting=csv.QUOTE_NONE,  # quote marks belong to the sentences, not to the file format
    dtype=str,
    keep_default_na=False,  # a sentence like "NA" must stay a sentence
)
test_raw = test_raw[["en", "ru"]]

print("training pairs:", len(train_raw))
print("test pairs:", len(test_raw))
table(train_raw.sample(6, random_state=SEED))
```

<pre class="tfs-printed" markdown="0"><code>training pairs: 541666
test pairs: 36385</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">en</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ru</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Tom says that he knows you.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том говорит, что знает тебя.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Do you want us to help?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хотите, мы поможем?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Mary said that she&#x27;d come.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мэри сказала, что придёт.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Do you think Cookie would be a good name for a dog?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Как ты думаешь, Куки - хорошая кличка для собаки?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">A lot of people think Buenos Aires is located in Brazil.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Многие думают, что Буэнос-Айрес находится в Бразилии.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">What you&#x27;re saying now has nothing to do with the question.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">То, что ты сейчас говоришь, не имеет отношения к вопросу.</td></tr></tbody></table></div>

Прежде чем чистить данные, их нужно почитать. В Tatoeba вы сразу заметите Тома. Самые плодовитые авторы пишут свои примеры про него, а если нужна героиня, то про Мэри. Том всем так надоел, что в 2019 году проект [обсуждал, не запретить ли обоих](https://blog.tatoeba.org/2019/08/should-we-stop-sentences-with-tom-and.html). Решили не запрещать.

Посчитаем, в какой доле английских предложений встречается каждый:

```python
for name in ["Tom", "Mary"]:
    share = train_raw.en.str.contains(rf"\b{name}\b").mean()
    print(f"{name} appears in {share:.1%} of the English sentences")
```

<pre class="tfs-printed" markdown="0"><code>Tom appears in 22.8% of the English sentences
Mary appears in 4.5% of the English sentences</code></pre>

По-русски Том ещё и склоняется, так что нам встретятся *Том*, *Тома*, *Тому*, *Томом* и *о Томе*. Падежи наш переводчик выучит во многом на одном этом имени. И предложения о Томе будет переводить куда лучше, чем о ком-нибудь другом.

### Одна фраза и двадцать пять переводов {#one-sentence-many-translations}

У одного английского предложения часто бывает несколько русских переводов. И наоборот, одно русское может переводить несколько английских. Посчитаем, сколько переводов приходится на английское предложение в среднем:

```python
translations_per_sentence = train_raw.groupby("en").size()

print("distinct English sentences:", len(translations_per_sentence))
print("translations per sentence, on average:", round(translations_per_sentence.mean(), 2))
```

<pre class="tfs-printed" markdown="0"><code>distinct English sentences: 378850
translations per sentence, on average: 1.43</code></pre>

А вот у какого предложения переводов больше всего:

```python
champion = translations_per_sentence.idxmax()
its_translations = list(train_raw[train_raw.en == champion].ru)
print(repr(champion), "has", len(its_translations), "translations")

rows = []
for start in range(0, len(its_translations), 5):
    rows.append(its_translations[start : start + 5])
token_chips(rows, role="dec", mark_spaces=False)
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>&quot;He&#x27;s stupid.&quot; has 25 translations</code></pre>

<img class="tfs-output" src="/assets/posts/tfs/01/output-05.png" alt="Двадцать пять русских переводов фразы «He’s stupid.»" loading="lazy">

Неверных переводов здесь нет, просто одни грубее, другие образнее. Запомните эту картинку до четвёртого урока. Там будет метрика, которая сверяет ответ модели с одним-единственным образцом и снижает оценку даже совершенно правильным ответам.

Из-за таких переводов будет непросто и разделить данные на части, но об этом чуть позже. Сначала приведём текст в порядок.

### Нормализация {#normalization}

Один и тот же текст можно набрать по-разному. Посчитаем, какие кавычки и тире встречаются в корпусе:

```python
char_counts = collections.Counter("".join(train_raw.en) + "".join(train_raw.ru))

rows = []
for char in "\"«»„“”'‘’-–—…":
    if char_counts[char] > 0:
        name = unicodedata.name(char)
        rows.append({"character": char, "Unicode name": name, "count": char_counts[char]})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">character</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Unicode name</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">count</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">&quot;</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">QUOTATION MARK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">17,843</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">«</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">LEFT-POINTING DOUBLE ANGLE QUOTATION MARK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,211</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">»</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">RIGHT-POINTING DOUBLE ANGLE QUOTATION MARK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,210</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">„</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">DOUBLE LOW-9 QUOTATION MARK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">6</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">“</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">LEFT DOUBLE QUOTATION MARK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">83</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">”</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">RIGHT DOUBLE QUOTATION MARK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">78</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">&#x27;</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">APOSTROPHE</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">191,728</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">‘</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">LEFT SINGLE QUOTATION MARK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">33</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">’</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">RIGHT SINGLE QUOTATION MARK</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">292</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">-</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">HYPHEN-MINUS</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32,740</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">–</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">EN DASH</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">383</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">—</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">EM DASH</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">5,224</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">HORIZONTAL ELLIPSIS</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">26</td></tr></tbody></table></div>

Иногда это дело вкуса: кому-то нравятся `«ёлочки»`, кому-то `"прямые кавычки"`. А иногда разницы вообще не видно. Вот буква `й`. Она может храниться как один знак, а может как два: сначала `и`, а за ней комбинируемая кратка, значок, который шрифт рисует поверх предыдущей буквы.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/01/ru/normalization-light.png" width="760" alt="Две записи одной и той же буквы й. Слева один символ U+0439, справа буква и U+0438 с комбинируемой краткой U+0306; NFKC превращает вторую запись в первую" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/01/ru/normalization-dark.png" width="760" alt="Две записи одной и той же буквы й. Слева один символ U+0439, справа буква и U+0438 с комбинируемой краткой U+0306; NFKC превращает вторую запись в первую" loading="lazy">

Мы в обоих случаях видим одну и ту же букву. А Python видит две разные строки:

```python
one_code_point = "\u0439"
two_code_points = "\u0438\u0306"

print(one_code_point, two_code_points)
print(one_code_point == two_code_points)
print(len(one_code_point), len(two_code_points))
```

<pre class="tfs-printed" markdown="0"><code>й й
False
1 2</code></pre>

Строки не равны, в первой один знак, во второй два. Если токенизатор об этом не знает, он заведёт на одну букву два токена, и модель будет дважды учить одно и то же.

На такой случай в Unicode есть *нормальные формы*, то есть правила, по которым разные записи приводят к одной. Мы возьмём форму *NFKC*. Она соединяет букву и значок над ней в один знак. Заодно она заменяет обычными подстрочные цифры, неразрывные пробелы и многоточие из одного знака `…`:

```python
print(unicodedata.normalize("NFKC", two_code_points) == one_code_point)
print(unicodedata.normalize("NFKC", "H₂O"))
nbsp = "\u00a0"  # a non-breaking space
print(repr(unicodedata.normalize("NFKC", "two" + nbsp + "words")))
```

<pre class="tfs-printed" markdown="0"><code>True
H2O
&#x27;two words&#x27;</code></pre>

К NFKC добавим четыре своих правила:

1. Убираем комбинируемые знаки, которые остались после NFKC. В некоторых предложениях Tatoeba проставлены ударения (`То́му`), а на письме их обычно не ставят.
2. Все кавычки и апострофы делаем прямыми, а все тире длинными, `—`.
3. Дефис между пробелами считаем тире.
4. Несколько пробелов подряд заменяем одним.

Тут надо быть осторожнее. Чего не останется после нормализации, того модель никогда не сможет ни прочитать, ни написать. Наша, например, никогда не напишет кавычки-ёлочки.

```python
QUOTES = {"«": '"', "»": '"', "„": '"', "“": '"', "”": '"', "‘": "'", "’": "'", "–": "—"}


def normalize(text):
    text = unicodedata.normalize("NFKC", text)

    # Unicode category "Mn" is a combining mark, such as a stress accent
    kept = [char for char in text if unicodedata.category(char) != "Mn"]
    text = "".join(kept)

    for fancy, plain in QUOTES.items():
        text = text.replace(fancy, plain)

    text = re.sub(r"\s+-\s+", " — ", text)  # " - " is a dash
    text = re.sub(r"\s+", " ", text)  # one space between words
    return text.strip()
```

Функция будет обрабатывать миллион предложений, поэтому сначала испытаем её на четырёх:

```python
examples = [
    "Он сказал: «Я не знаю».",
    "То́му было нечего пить.",
    "Wait a second - what?",
    "It’s 5 o’clock…",
]

rows = []
for before in examples:
    rows.append({"before": before, "after": normalize(before)})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">before</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">after</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Он сказал: «Я не знаю».</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Он сказал: &quot;Я не знаю&quot;.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">То́му было нечего пить.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Тому было нечего пить.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Wait a second - what?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Wait a second — what?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">It’s 5 o’clock…</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">It&#x27;s 5 o&#x27;clock...</td></tr></tbody></table></div>

Работает. Теперь обработаем обе стороны обоих наборов и посчитаем, сколько обучающих предложений изменилось:

```python
train = train_raw.copy()
train["en"] = train_raw.en.map(normalize)
train["ru"] = train_raw.ru.map(normalize)

test = test_raw.copy()
test["en"] = test_raw.en.map(normalize)
test["ru"] = test_raw.ru.map(normalize)

changed = (train.en != train_raw.en).sum() + (train.ru != train_raw.ru).sum()
print("changed:", changed, "of", 2 * len(train), "training sentences")
```

<pre class="tfs-printed" markdown="0"><code>changed: 10225 of 1083332 training sentences</code></pre>

Меньше одного из ста.

### Нужные фильтры и один лишний {#filters-and-one-we-dont-apply}

Пару мы выбрасываем, когда она явно испорчена: в английском предложении есть кириллица или в русском её совсем нет. Предложения длиннее 40 слов тоже не берём: в Tatoeba это верный знак, что вместо предложения туда попал целый абзац. Каждая проверка ниже даёт столбец из `True` и `False`, по одному значению на пару:

```python
CYRILLIC = r"[а-яё]"


def word_count(sentences):
    return sentences.str.split().str.len()


cyrillic_in_english = train.en.str.contains(CYRILLIC, case=False)
no_cyrillic_in_russian = ~train.ru.str.contains(CYRILLIC, case=False)
too_long = (word_count(train.en) > 40) | (word_count(train.ru) > 40)

print("Cyrillic on the English side:", cyrillic_in_english.sum())
print("no Cyrillic on the Russian side:", no_cyrillic_in_russian.sum())
print("longer than 40 words:", too_long.sum())
```

<pre class="tfs-printed" markdown="0"><code>Cyrillic on the English side: 22
no Cyrillic on the Russian side: 0
longer than 40 words: 243</code></pre>

Вот две пары, где в английском предложении нашлась кириллица:

```python
table(train[cyrillic_in_english].head(2))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">en</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ru</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">You have added a comment, not a translation. To add a translation, click on the &quot;あ→а&quot; icon above the sentence.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Вы добавили комментарий, а не перевод. Чтобы добавить перевод, щёлкните по значку &quot;あ→а&quot; над предложением.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I sent her birthday present bу post.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я послал ей подарок ко дню рождения по почте.</td></tr></tbody></table></div>

Первая попала туда из интерфейса самой Tatoeba, и значок `あ→а` в ней кончается кириллической `а`. А во второй опечатка, которую глазами не увидеть. В `bу post` буква `у` русская.

Для модели это разные символы, поэтому испорченные пары мы выбросим. И повторы тоже: после нормализации некоторые пары стали одинаковыми.

```python
broken = cyrillic_in_english | no_cyrillic_in_russian | too_long
train = train[~broken]

size_before = len(train)
train = train.drop_duplicates()
print("duplicates removed:", size_before - len(train))
```

<pre class="tfs-printed" markdown="0"><code>duplicates removed: 66</code></pre>

Когда готовят данные для перевода, часто выбрасывают ещё и пары, где одна сторона втрое длиннее другой. Считается, что предложения там перепутаны. Но сначала посмотрим, что именно мы бы выбросили:

```python
length_ratio = train.en.str.len() / train.ru.str.len()
flagged = train[(length_ratio > 3) | (length_ratio < 1 / 3)]

print("the length-ratio filter would remove", len(flagged), "pairs, for example:")
table(flagged.sample(min(6, len(flagged)), random_state=SEED))
```

<pre class="tfs-printed" markdown="0"><code>the length-ratio filter would remove 73 pairs, for example:</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">en</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">ru</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">At ease.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Чувствуйте себя непринуждённо.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">The volume is over there.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Том там.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Is she sleeping?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Спит?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">You took the words right out of my mouth.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">С языка снял.</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Is it too small?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Мал?</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I&#x27;m the one who&#x27;s right.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Прав я.</td></tr></tbody></table></div>

А переводы-то в основном хорошие! Это короткие разговорные ответы и идиомы вроде «С языка снял». (В «Том там» речь для разнообразия о книге.) Такой фильтр придумали для корпусов, которые автоматически собирают из интернета, в них много мусора. Tatoeba пишут люди, так что эти пары мы оставим.

### Убираем из обучения тестовые предложения {#the-test-set-must-stay-unseen}

Тестовые предложения взяли из той же Tatoeba, что и наши обучающие. Если тестовое предложение попалось и при обучении, модель может просто вспомнить ответ. Тогда оценка уже ничего не скажет о качестве перевода. Это называется *загрязнением данных*.

Сравнивать строки точь-в-точь мало: `Хватит!` и `хватит.` для нас одно и то же предложение. Поэтому для каждого предложения сделаем *отпечаток* и сравнивать будем отпечатки. В отпечатке все буквы строчные, нет ни знаков препинания, ни пробелов. А ещё `ё` заменена на `е`, потому что точки над ней ставят когда как.

```python
def fingerprint(text):
    text = text.casefold()  # lowercase that also handles special cases like ß
    text = text.replace("ё", "е")
    return re.sub(r"[\W_]+", "", text)  # drop everything that is not a letter or a digit


print(fingerprint("Хватит!"), fingerprint("хватит."), fingerprint("Ты безнадёжна!"))
```

<pre class="tfs-printed" markdown="0"><code>хватит хватит тыбезнадежна</code></pre>

Обучающую пару считаем утечкой, если отпечаток её английского или русского предложения совпал с отпечатком какого-нибудь тестового. Попробуем сравнить и строки, и отпечатки, а потом выбросим всё, что нашли по отпечаткам:

```python
test_en_prints = set(test.en.map(fingerprint))
test_ru_prints = set(test.ru.map(fingerprint))

exact_en = train.en.isin(set(test.en))
exact_ru = train.ru.isin(set(test.ru))
print("pairs that share a sentence with the test set")
print("  exact strings:", (exact_en | exact_ru).sum())

printed_en = train.en.map(fingerprint).isin(test_en_prints)
printed_ru = train.ru.map(fingerprint).isin(test_ru_prints)
leaks = printed_en | printed_ru
print("  fingerprints:", leaks.sum())

train = train[~leaks]
print("training pairs left:", len(train))
```

<pre class="tfs-printed" markdown="0"><code>pairs that share a sentence with the test set
  exact strings: 21990
  fingerprints: 22873
training pairs left: 518463</code></pre>

По отпечаткам нашлось на несколько сотен пар больше, чем по точному совпадению строк.

### Валидация без утечек {#a-validation-split-that-doesnt-leak}

Нужны ещё и *валидационные данные*. Модель на них не учится, по ним выбирают настройки и решают, когда остановить обучение. Обычно для этого откладывают случайные пары, скажем 2 %. У нас так нельзя, и вот почему. На картинке настоящие пары из наших данных, каждая линия соединяет предложение с его переводом:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/01/ru/leakage-light.png" width="760" alt="Случайное разделение даёт утечку, а разделение целыми группами нет. Слева пара «Cut it out!» / «Прекрати!» ушла в валидацию, хотя оба её предложения остались и в обучающих парах; справа вся группа целиком оказалась в валидации" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/01/ru/leakage-dark.png" width="760" alt="Случайное разделение даёт утечку, а разделение целыми группами нет. Слева пара «Cut it out!» / «Прекрати!» ушла в валидацию, хотя оба её предложения остались и в обучающих парах; справа вся группа целиком оказалась в валидации" loading="lazy">

Слева пара `Cut it out!` → `Прекрати!` ушла в валидацию. Но оба её предложения остались и в обучении, только в составе других пар. На проверке модель просто вспомнит нужный ответ.

Поэтому делить данные будем целыми группами. Два предложения попадают в одну группу, если они связаны переводом, напрямую или через другие предложения. Если считать предложения вершинами графа, а пары рёбрами, такие группы называются *связными компонентами*. Искать их удобно с помощью *системы непересекающихся множеств* (union-find), есть такая классическая структура данных.

Вначале каждое предложение само себе группа. У каждого записан «родитель» из той же группы. Если переходить от родителя к родителю, придёшь к *корню*, он у всей группы один. Поэтому, чтобы узнать, в одной ли группе два предложения, достаточно сравнить их корни.

Предложения из одной пары должны быть вместе. Поэтому для каждой пары берём корни двух групп и записываем один родителем другого.

```python
class UnionFind:
    def __init__(self):
        self.parent = {}  # sentence -> its parent; a root is its own parent

    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x  # a sentence seen for the first time is a group of one

        root = x
        while self.parent[root] != root:
            root = self.parent[root]

        # path compression: point everything on the way straight at the root
        while self.parent[x] != root:
            next_x = self.parent[x]
            self.parent[x] = root
            x = next_x
        return root

    def union(self, a, b):
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a != root_b:
            self.parent[root_a] = root_b  # the two groups become one
```

Второй цикл в `find` нужен для скорости. Без него цепочка родителей может стать очень длинной, и каждый поиск будет проходить её с начала до конца. А с ним после поиска все предложения, которые в нём встретились, указывают прямо на корень. В следующий раз искать придётся меньше:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/01/ru/union-find-light.png" width="820" alt="После поиска все предложения, которые в нём встретились, указывают прямо на корень. Слева поиск find идёт от «Cut it out!» через «Перестань!» и «Прекрати!» к корню «Прекрати это!»; справа, уже после поиска, «Cut it out!» и «Перестань!» указывают прямо на корень." loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/01/ru/union-find-dark.png" width="820" alt="После поиска все предложения, которые в нём встретились, указывают прямо на корень. Слева поиск find идёт от «Cut it out!» через «Перестань!» и «Прекрати!» к корню «Прекрати это!»; справа, уже после поиска, «Cut it out!» и «Перестань!» указывают прямо на корень." loading="lazy">

Проверим на восьми парах вокруг `Cut it out!` и одной посторонней. Вместе с предложением храним его язык, `("en", "Stop it.")`, потому что имя или число может встретиться на обеих сторонах.

```python
example_pairs = [
    ("Cut it out!", "Перестань!"),
    ("Stop it.", "Перестань!"),
    ("Cut it out!", "Прекрати!"),
    ("Stop that!", "Прекрати!"),
    ("Stop it.", "Прекрати это!"),
    ("Stop that!", "Прекрати это!"),
    ("Cut it out!", "Хватит!"),
    ("Enough!", "Хватит!"),
    ("I'm hungry.", "Я голоден."),
]

groups = UnionFind()
for en, ru in example_pairs:
    groups.union(("en", en), ("ru", ru))

rows = []
for en, ru in example_pairs:
    root_language, root_sentence = groups.find(("en", en))
    rows.append({"English": en, "Russian": ru, "group (its root)": root_sentence})
table(pd.DataFrame(rows))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">English</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">Russian</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">group (its root)</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Cut it out!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Перестань!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хватит!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Stop it.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Перестань!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хватит!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Cut it out!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Прекрати!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хватит!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Stop that!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Прекрати!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хватит!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Stop it.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Прекрати это!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хватит!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Stop that!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Прекрати это!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хватит!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Cut it out!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хватит!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хватит!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Enough!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хватит!</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Хватит!</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">I&#x27;m hungry.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я голоден.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Я голоден.</td></tr></tbody></table></div>

Восемь пар попали в одну группу, посторонняя осталась сама по себе. Корень здесь, правда, другой, чем на рисунке. На рисунке дерево после шестой пары, а седьмая сделала корнем `Хватит!`.

Теперь возьмём все обучающие пары, каждой поставим метку её группы и посчитаем, сколько получилось групп и какая самая большая:

```python
start = time.perf_counter()

groups = UnionFind()
for en, ru in zip(train.en, train.ru):
    groups.union(("en", en), ("ru", ru))

labels = []
for en in train.en:
    root = groups.find(("en", en))
    labels.append(str(root))  # a pair is labeled with the root of its group
train = train.assign(group=labels)
print("done in", round(time.perf_counter() - start, 1), "s")

group_sizes = train.groupby("group").size()
print("groups:", len(group_sizes))
print("groups with more than one pair:", (group_sizes > 1).sum())
print("pairs in the largest group:", group_sizes.max())
```

<pre class="tfs-printed" markdown="0"><code>done in 1.7 s
groups: 324245
groups with more than one pair: 106467
pairs in the largest group: 84</code></pre>

В трети групп больше одной пары, а в самой большой их 84. Это всевозможные способы велеть человеку прекратить или уйти. Вот часть из них:

```python
largest = train[train.group == group_sizes.idxmax()]
some_english = sorted(set(largest.en))[:12]
some_russian = sorted(set(largest.ru))[:12]

token_chips([some_english], role="enc", mark_spaces=False)
token_chips([some_russian], role="dec", mark_spaces=False)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/01/output-06.png" alt="Английские предложения из самой большой группы" loading="lazy">

<img class="tfs-output" src="/assets/posts/tfs/01/output-07.png" alt="Русские предложения из той же группы" loading="lazy">

Сравним два способа разделить данные. Функция `leak_rate` считает долю валидационных пар, у которых английское или русское предложение встречается где-нибудь и в обучающих данных:

```python
def leak_rate(train_part, valid_part):
    seen_english = set(train_part.en)
    seen_russian = set(train_part.ru)
    leaked = valid_part.en.isin(seen_english) | valid_part.ru.isin(seen_russian)
    return leaked.mean()
```

Сначала разделим случайно. Каждая пара с вероятностью 2 % попадает в валидацию.

```python
VAL_SHARE = 0.02
rng = np.random.default_rng(SEED)

random_valid = rng.random(len(train)) < VAL_SHARE
random_leak = leak_rate(train[~random_valid], train[random_valid])
print(f"random split: {random_leak:.1%} of validation pairs leak")
```

<pre class="tfs-printed" markdown="0"><code>random split: 57.2% of validation pairs leak</code></pre>

Больше половины валидационных пар с утечкой, на такой проверке модель могла бы отвечать по памяти. Теперь выберем 2 % групп и отправим в валидацию все их пары.

```python
all_groups = train.group.unique()
n_valid_groups = int(VAL_SHARE * len(all_groups))
valid_groups = rng.choice(all_groups, size=n_valid_groups, replace=False)
in_valid = train.group.isin(set(valid_groups))

valid = train[in_valid].drop(columns="group")
train = train[~in_valid].drop(columns="group")

group_leak = leak_rate(train, valid)
print(f"split by groups: {group_leak:.1%} of validation pairs leak")
assert group_leak == 0  # stops the notebook if a single pair leaks

print("train:", len(train), "validation:", len(valid), "test:", len(test))
```

<pre class="tfs-printed" markdown="0"><code>split by groups: 0.0% of validation pairs leak
train: 508093 validation: 10370 test: 36385</code></pre>

Ни одной общей строки, а в валидации набралось чуть больше десяти тысяч пар. Правда, сравнивали мы сами строки, без отпечатков. Так что `Хватит!` и `Хватит.` всё ещё могли попасть в разные части.

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Подумайте, что не должно оказаться в обеих частях сразу, и делите данные по этому признаку. У нас это предложения. Медицинские снимки пришлось бы делить по пациентам, а код по репозиториям.
</div>

Сохраним все три части в файлы. В конце урока мы их опубликуем, и второй урок начнётся с этих же предложений.

```python
DATA_DIR = WORK_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

splits = {"train": train, "validation": valid, "test": test}
for name, frame in splits.items():
    frame.reset_index(drop=True).to_parquet(DATA_DIR / f"{name}.parquet")

print(sorted(path.name for path in DATA_DIR.iterdir()))
```

<pre class="tfs-printed" markdown="0"><code>[&#x27;test.parquet&#x27;, &#x27;train.parquet&#x27;, &#x27;validation.parquet&#x27;]</code></pre>

## 3. Почему не слова и не буквы
{: id="3-why-not-words-and-why-not-characters"}

Зачем вообще нужен какой-то BPE? Можно же завести по токену на каждое слово. Или по токену на букву. Пробовали и так, и так, и оба способа подводят.

Начнём со слов. Каждому нужен свой номер, а новые слова никогда не кончаются. Проверим: будем читать обучающие данные и через каждую тысячу слов записывать, сколько среди прочитанных разных:

```python
WORD = re.compile(r"\w+")  # a run of letters or digits


def vocabulary_growth(sentences, every=1_000):
    seen = set()
    words_read = 0
    n_points, v_points = [], []
    for sentence in sentences:
        for word in WORD.findall(sentence.lower()):
            seen.add(word)
            words_read += 1
            if words_read % every == 0:
                n_points.append(words_read)
                v_points.append(len(seen))
    return np.array(n_points), np.array(v_points)


shuffled = train.sample(frac=1, random_state=SEED)
growth = {"en": vocabulary_growth(shuffled.en), "ru": vocabulary_growth(shuffled.ru)}
```

Чем больше прочитано, тем реже попадаются новые слова, но совсем они не кончаются. Это наблюдение называется *законом Хипса*:

$$V(N) = K N^{\beta}, \qquad 0 < \beta < 1,$$

где $$N$$ — число прочитанных слов, $$V(N)$$ показывает, сколько среди них разных, а $$K$$ и $$\beta$$ свои у каждого языка и текста. Чем больше $$\beta$$, тем быстрее появляются новые словоформы. Например, при $$\beta = 0{,}5$$ в тексте вчетверо длиннее разных слов будет вдвое больше.

Если взять логарифмы, закон превращается в прямую с наклоном $$\beta$$. Её проведёт через наши точки функция `np.polyfit`. На графике сплошной линией показано, что мы насчитали, а пунктиром сам закон:

```python
fig, ax = plt.subplots()

for lang, color in [("en", COLORS["enc"]), ("ru", COLORS["dec"])]:
    n, v = growth[lang]
    beta, log_k = np.polyfit(np.log(n), np.log(v), 1)
    label = f"{lang}: β = {beta:.2f}, {v[-1]:,} distinct words"
    ax.loglog(n, v, color=color, label=label)
    fitted = np.exp(log_k) * n**beta  # the fitted law, dashed
    ax.loglog(n, fitted, color=color, linestyle=(0, (2, 3)), linewidth=1.2)

ax.set_xlabel("words read, N")
ax.set_ylabel("distinct words, V(N)")
ax.set_title("Russian keeps producing new word forms")
ax.legend(loc="upper left")
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/01/ru/output-08.png" alt="Новые русские словоформы не кончаются и появляются быстрее английских." loading="lazy">

Для английского $$\beta$$ вышла 0,43, для русского 0,53. В конце русский словарь втрое больше английского, хотя самих слов на русской стороне меньше. Всё из-за морфологии. Для словарного токенизатора `понимать, понимаю, понимаешь, понимание, недопонимание, понимания, …` — это просто разные строки, никак друг с другом не связанные. А английский во многих из этих случаев обходится одним `understand`.

Многие слова ещё и встречаются очень редко. Посчитаем, какая доля разных слов попалась во всех обучающих данных всего один раз. У лингвистов для таких слов есть название *hapax legomena*, «сказанное однажды»:

```python
word_freqs = {}
for lang in ["en", "ru"]:
    counts = collections.Counter()
    for sentence in train[lang]:
        counts.update(WORD.findall(sentence.lower()))
    word_freqs[lang] = counts

    seen_once = 0
    for count in counts.values():
        if count == 1:
            seen_once += 1
    print(f"{lang}: {seen_once / len(counts):.0%} of distinct words occur once")
```

<pre class="tfs-printed" markdown="0"><code>en: 33% of distinct words occur once
ru: 42% of distinct words occur once</code></pre>

С одного раза модель ничего о слове не узнает. Да и словарь нельзя увеличивать бесконечно. Оставим 30 000 самых частых обучающих слов: английские поместятся все, а русские нет. И посмотрим, какая доля валидационных слов оказалась *вне словаря* (out-of-vocabulary, OOV):

```python
def oov_rate(counts, valid_sentences, size=30_000):
    vocabulary = set()
    for word, _ in counts.most_common(size):
        vocabulary.add(word)

    total, unknown = 0, 0
    for sentence in valid_sentences:
        for word in WORD.findall(sentence.lower()):
            total += 1
            if word not in vocabulary:
                unknown += 1
    return unknown / total


for lang in ["en", "ru"]:
    rate = oov_rate(word_freqs[lang], valid[lang])
    print(f"{lang}: {rate:.2%} of validation words are unknown")
```

<pre class="tfs-printed" markdown="0"><code>en: 0.35% of validation words are unknown
ru: 3.33% of validation words are unknown</code></pre>

<p class="takeaway" markdown="1">В словаре не нашлось 3,33 % русских слов. Английских всего 0,35 %, почти в десять раз меньше.</p>

Любое незнакомое слово заменяется одной и той же заглушкой. Ни прочитать его, ни написать модель уже не может. А в русском под замену попадают как раз редкие формы, без которых переводчику не обойтись.

Хорошо, тогда по токену на букву. Незнакомых слов не будет, но последовательности станут намного длиннее:

```python
for lang in ["en", "ru"]:
    chars = valid[lang].str.len().mean()
    words = word_count(valid[lang]).mean()
    print(f"{lang}: {chars:.1f} characters, {words:.1f} words per sentence;")
    print(f"    {chars / words:.1f} times longer in characters")
```

<pre class="tfs-printed" markdown="0"><code>en: 31.0 characters, 6.2 words per sentence;
    5.0 times longer in characters
ru: 31.0 characters, 5.4 words per sentence;
    5.7 times longer in characters</code></pre>

В буквах английское предложение впятеро длиннее, чем в словах, а русское почти вшестеро. Чем это плохо? Главный механизм трансформера, внимание, сравнивает каждую позицию с каждой, мы увидим это во [втором уроке](/blog/2026/transformers-from-scratch-02-transformer/). Поэтому его цена растёт как квадрат длины последовательности $$T$$:

$$\text{цена} \propto T^2 \quad\Rightarrow\quad \frac{\text{цена}_{\text{буквы}}}{\text{цена}_{\text{слова}}} =
\left(\frac{T_{\text{буквы}}}{T_{\text{слова}}}\right)^2.$$

Получается, что с буквами внимание обходится в десятки раз дороже, чем со словами. А модели, прежде чем взяться за смысл, ещё нужно выучить правописание.

Можно сделать иначе. Частые слова оставить целыми, а редкие складывать из частых кусочков. Тогда можно записать любую строку, в крайнем случае по буквам. Это называется *подсловной* токенизацией, и кусочки для неё чаще всего находят с помощью BPE.

## 4. BPE с нуля
{: id="4-bpe-from-scratch"}

BPE придумал в 1994 году Филип Гейдж, чтобы сжимать файлы. Находим самую частую пару соседних байтов, везде заменяем её байтом, которого в файле нет, и повторяем. Вот и весь алгоритм.

В 2016 году [Зеннрих, Хэддоу и Бёрч](https://arxiv.org/abs/1508.07909) проделали то же самое с буквами в словах и получили кусочки, удобные для перевода. Так построены и все пять токенизаторов из первого раздела.

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/01/ru/bpe-loop-light.png" width="560" alt="Обучение BPE повторяет четыре шага. Посчитать пары соседних символов, взять самую частую, слить её везде, добавить новый символ в словарь и повторять, пока словарь не заполнится." loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/01/ru/bpe-loop-dark.png" width="560" alt="Обучение BPE повторяет четыре шага. Посчитать пары соседних символов, взять самую частую, слить её везде, добавить новый символ в словарь и повторять, пока словарь не заполнится." loading="lazy">

Сначала каждое слово записано по буквам, и каждую букву мы называем *символом*. Берём самую частую пару соседних символов, сливаем её в один новый символ и добавляем его в словарь. И так много раз подряд.

Частые слова в конце концов становятся одним символом, потому что их части сливали снова и снова. Редкие так и остаются в кусках, но эти куски годятся и для других слов.

### Предварительное разбиение {#pre-tokenization}

Слияния никогда не переходят границу слова, поэтому сначала текст разбивают на слова и знаки препинания. Пробел остаётся при слове, которое стоит за ним, и записывается как `▁`. Так принято в токенизаторе SentencePiece ([Кудо и Ричардсон, 2018](https://arxiv.org/abs/1808.06226)).

У GPT-4o мы видели то же самое, `␣strawberry`. По пробелу модель отличает начало слова от середины. Да и раскодировать текст просто, достаточно соединить все токены подряд.

Делит текст *регулярное выражение*, то есть шаблон для поиска в строке. В нём два варианта. Первый, <code markdown="0">&nbsp;?\w+</code>, находит буквы и цифры с пробелом впереди или без него. Второй, <code markdown="0">&nbsp;?[^\w\s]+</code>, так же находит знаки препинания. Перед самым первым словом функция `pretokenize` ставит пробел сама, чтобы оно не отличалось от остальных.

```python
PRE_TOKEN = re.compile(r" ?\w+| ?[^\w\s]+")


def pretokenize(text):
    pieces = PRE_TOKEN.findall(" " + text)  # the leading space marks the first word too
    return [piece.replace(" ", "▁") for piece in pieces]


print(pretokenize(RU_EXAMPLE))
print(pretokenize("Let's go — now!"))
```

<pre class="tfs-printed" markdown="0"><code>[&#x27;▁Исследовательница&#x27;, &#x27;▁сказала&#x27;, &#x27;,&#x27;, &#x27;▁что&#x27;, &#x27;▁вымоталась&#x27;, &#x27;.&#x27;]
[&#x27;▁Let&#x27;, &quot;&#x27;&quot;, &#x27;s&#x27;, &#x27;▁go&#x27;, &#x27;▁—&#x27;, &#x27;▁now&#x27;, &#x27;!&#x27;]</code></pre>

### Считаем пары на игрушечном корпусе {#counting-pairs-on-a-toy-corpus}

Миллион предложений пока подождёт. Возьмём три слова, на них всё можно пересчитать вручную. Слово хранится как кортеж своих символов, а рядом записано, сколько раз оно встретилось. Функция `pair_counts` складывает частоты всех соседних пар, и мы напечатаем пять самых частых:

```python
toy = {
    tuple("▁понимание"): 5,
    tuple("▁недопонимание"): 3,
    tuple("▁понимать"): 4,
}


def pair_counts(words):
    counts = collections.Counter()
    for word, freq in words.items():
        for left, right in zip(word, word[1:]):  # every adjacent pair in the word
            counts[left, right] += freq
    return counts


pair_counts(toy).most_common(5)
```

<pre class="tfs-printed" markdown="0"><code>[((&#x27;н&#x27;, &#x27;и&#x27;), 20),
 ((&#x27;п&#x27;, &#x27;о&#x27;), 12),
 ((&#x27;о&#x27;, &#x27;н&#x27;), 12),
 ((&#x27;и&#x27;, &#x27;м&#x27;), 12),
 ((&#x27;м&#x27;, &#x27;а&#x27;), 12)]</code></pre>

Чаще всех встречается `н` + `и`. Слово `понимание` попалось пять раз, и эта пара стоит в нём дважды. В слове `недопонимание` (три раза) тоже дважды, а в `понимать` (четыре раза) один раз. Получается $$2 \cdot 5 + 2 \cdot 3 + 1 \cdot 4 = 20$$.

Теперь то же самое в общем виде. Пусть $$f(w)$$ — частота слова $$w$$ в корпусе, а $$n_{ab}(w)$$ показывает, сколько раз в его нынешней записи сразу за символом $$a$$ стоит символ $$b$$. Тогда частота пары равна

$$c(a, b) = \sum_{w} f(w)\, n_{ab}(w),$$

и на каждом шаге мы сливаем самую частую пару

$$(a^*, b^*) = \operatorname*{arg\,max}_{(a, b)} c(a, b).$$

Следом в нашем списке стоят сразу четыре пары с одинаковой частотой, 12. Какую из них сливать? Подойдёт любое правило, лишь бы один и тот же корпус всегда давал один и тот же токенизатор. Мы возьмём пару, которую считает большей Python, а он сравнивает строки по кодам символов Unicode:

```python
def most_frequent_pair(counts):
    best_pair, best_count = None, 0
    for pair, count in counts.items():
        if count > best_count or (count == best_count and pair > best_pair):
            best_pair, best_count = pair, count
    return best_pair


most_frequent_pair(pair_counts(toy))
```

<pre class="tfs-printed" markdown="0"><code>(&#x27;н&#x27;, &#x27;и&#x27;)</code></pre>

Чтобы слить пару, идём по слову слева направо и записываем его заново:

```python
def merge_word(word, pair):
    merged = []
    i = 0
    while i < len(word):
        if i + 1 < len(word) and (word[i], word[i + 1]) == pair:
            merged.append(word[i] + word[i + 1])  # two symbols become one
            i += 2
        else:
            merged.append(word[i])
            i += 1
    return tuple(merged)


before = tuple("▁недопонимание")
after = merge_word(before, ("н", "и"))
token_chips([before, after], labels=["before", "after"])
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/01/ru/output-09.png" alt="Слово «недопонимание» до и после слияния н + и" loading="lazy">

### Обучение в лоб {#the-straightforward-trainer}

Дальше всё это просто повторяется. Сделаем шесть слияний на игрушечном корпусе:

```python
def train_bpe_simple(words, n_merges):
    merges = []
    for _ in range(n_merges):
        counts = pair_counts(words)
        if not counts:  # every word is a single symbol, nothing left to merge
            break
        pair = most_frequent_pair(counts)
        merges.append(pair)

        merged_words = {}
        for word, freq in words.items():
            merged_words[merge_word(word, pair)] = freq
        words = merged_words
    return merges


train_bpe_simple(toy, 6)
```

<pre class="tfs-printed" markdown="0"><code>[(&#x27;н&#x27;, &#x27;и&#x27;),
 (&#x27;п&#x27;, &#x27;о&#x27;),
 (&#x27;по&#x27;, &#x27;ни&#x27;),
 (&#x27;пони&#x27;, &#x27;м&#x27;),
 (&#x27;поним&#x27;, &#x27;а&#x27;),
 (&#x27;▁&#x27;, &#x27;понима&#x27;)]</code></pre>

Новые слияния собираются из прежних. Сначала появилось `ни`, потом `по`, а вместе они дали `пони`. Да, внутри слова «понимание» нашёлся пони. Ещё три слияния, и сложилась вся основа `▁понима`.

Теперь возьмём настоящие тексты. Посчитаем слова в 40 000 предложений, английских и русских вместе, и сделаем 300 слияний.

```python
def word_counts(sentences):
    counts = collections.Counter()
    for sentence in sentences:
        counts.update(pretokenize(sentence))

    words = {}
    for word, freq in counts.items():
        words[tuple(word)] = freq
    return words


SAMPLE_SENTENCES = 40_000
SAMPLE_MERGES = 300

sample = pd.concat([train.en, train.ru]).sample(SAMPLE_SENTENCES, random_state=SEED)
sample_words = word_counts(sample)
print("distinct words in the sample:", len(sample_words))

start = time.perf_counter()
simple_merges = train_bpe_simple(sample_words, SAMPLE_MERGES)
simple_seconds = time.perf_counter() - start
print(len(simple_merges), "merges in", round(simple_seconds, 1), "s")
```

<pre class="tfs-printed" markdown="0"><code>distinct words in the sample: 23926
300 merges in 12.0 s</code></pre>

Вот первые тридцать:

```python
first_30 = ["".join(pair) for pair in simple_merges[:30]]
token_chips(
    [first_30[0:10], first_30[10:20], first_30[20:30]],
    labels=["merges 1–10", "11–20", "21–30"],
)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/01/ru/output-10.png" alt="Первые тридцать слияний на 40 000 предложений" loading="lazy">

Начала слов вроде `▁t`, `▁н`, `▁п` стоят здесь вперемешку с частыми слогами обоих языков. Есть и целые короткие слова. А в третьем ряду уже сложился `▁Том`, вот что значит попасть в каждое пятое предложение.

Во втором ряду `▁T` как будто стоит дважды. Но одна из этих букв латинская `T`, а другая русская `Т`, с которой начинается `Том`. Выглядят они одинаково, а для программы это разные символы, как и `у` в `bу post`.

Всё работает верно, но медленно. При каждом слиянии мы заново пересчитываем все пары во всех словах. Обучение занимает время $$O(M \cdot L)$$, где $$M$$ — число слияний, а $$L$$ общее число символов во всех разных словах. На полных данных вырастет и то, и другое.

### Обучение без лишнего пересчёта {#the-incremental-trainer}

Большую часть можно и не пересчитывать, потому что одно слияние меняет мало. Вот слово из игрушечного корпуса до и после слияния `н` + `и`:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/01/ru/bpe-update-light.png" width="760" alt="Одно слияние меняет в слове всего несколько пар. После слияния н + и в слове ▁понимать, которое встречается 4 раза, пары (о, н), (н, и), (и, м) теряют по 4, новые пары (о, ни), (ни, м) получают по 4, у остальных счёт прежний." loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/01/ru/bpe-update-dark.png" width="760" alt="Одно слияние меняет в слове всего несколько пар. После слияния н + и в слове ▁понимать, которое встречается 4 раза, пары (о, н), (н, и), (и, м) теряют по 4, новые пары (о, ни), (ни, м) получают по 4, у остальных счёт прежний." loading="lazy">

Меняются только те пары, которых коснулось слияние, и только в тех словах, где есть сливаемая пара. Поэтому будем хранить между шагами две таблицы. В `pair_freq` записано, сколько раз каждая пара встречается в корпусе, а в `words_with_pair` номера слов, где она есть.

После слияния берём только затронутые слова. Функция `remove_pairs` убирает из таблиц все пары слова, потом слово переписывается, и `add_pairs` добавляет новые.

```python
def train_bpe(word_freqs, n_merges):
    words = [list(word) for word in word_freqs]  # current spelling of every word
    freqs = list(word_freqs.values())
    pair_freq = collections.Counter()
    words_with_pair = collections.defaultdict(set)  # pair -> indices of words with it

    def add_pairs(i):
        for pair in zip(words[i], words[i][1:]):
            pair_freq[pair] += freqs[i]
            words_with_pair[pair].add(i)

    def remove_pairs(i):
        for pair in zip(words[i], words[i][1:]):
            pair_freq[pair] -= freqs[i]
            if pair_freq[pair] == 0:
                del pair_freq[pair]
            words_with_pair[pair].discard(i)

    for i in range(len(words)):
        add_pairs(i)

    merges = []
    for _ in range(n_merges):
        if not pair_freq:
            break
        pair = most_frequent_pair(pair_freq)
        merges.append(pair)
        for i in list(words_with_pair[pair]):  # only the words that contain the pair change
            remove_pairs(i)
            words[i] = list(merge_word(words[i], pair))
            add_pairs(i)

    final_spelling = {}
    for word, spelling in zip(word_freqs, words):
        final_spelling[word] = tuple(spelling)
    return merges, final_spelling
```

Быстрый алгоритм годится, только если считает то же самое. Проверим на тех же словах и с тем же числом слияний:

```python
start = time.perf_counter()
fast_merges, _ = train_bpe(sample_words, SAMPLE_MERGES)
fast_seconds = time.perf_counter() - start

assert fast_merges == simple_merges
print("identical merges")
print("simple:", round(simple_seconds, 1), "s, incremental:", round(fast_seconds, 2), "s")
print(round(simple_seconds / fast_seconds), "times faster")
```

<pre class="tfs-printed" markdown="0"><code>identical merges
simple: 12.0 s, incremental: 0.46 s
26 times faster</code></pre>

Слияния совпали все до одного, а времени ушло в 26 раз меньше. С такой скоростью можно взять все обучающие данные и сделать 8000 слияний. Словарь у двух языков будет общий, и модели потом хватит на оба одной таблицы векторов (о ней раздел 6).

```python
N_MERGES = 8_000
all_words = word_counts(pd.concat([train.en, train.ru]))

start = time.perf_counter()
merges, segmentation = train_bpe(all_words, N_MERGES)
seconds = round(time.perf_counter() - start)
print(len(merges), "merges over", len(all_words), "distinct words in", seconds, "s")

alphabet = set()
for word in all_words:
    alphabet.update(word)
vocabulary_size = len(alphabet) + len(merges)
print("vocabulary:", len(alphabet), "characters +", len(merges), "merges")
print("          =", vocabulary_size, "symbols")
```

<pre class="tfs-printed" markdown="0"><code>8000 merges over 119567 distinct words in 15 s
vocabulary: 242 characters + 8000 merges
          = 8242 symbols</code></pre>

В словаре 242 буквы и знака, которые встретились в данных, и ещё по одному новому символу на каждое из 8000 слияний.

### Кодирование повторяет слияния по порядку {#encoding-replay-the-merges-in-order}

Чтобы разбить на токены новый текст, считать уже ничего не нужно. В каждом слове находим соседнюю пару, которую при обучении слили раньше всех (номер слияния называют *рангом*), и сливаем её. Повторяем, пока в слове не останется ни одной пары из таблицы слияний.

Порядок важен, потому что одни слияния собраны из других. Кусочек `▁недо` получился только потому, что раньше слили `▁н`, `▁не` и `до`. Проследим за всем словом:

```python
ranks = {}
for rank, pair in enumerate(merges):
    ranks[pair] = rank  # pair -> when it was merged: 0, 1, 2, ...


def encode_word(word, ranks, steps=None):
    symbols = list(word)
    while True:
        # find the adjacent pair with the lowest rank
        best_i, best_rank = None, None
        for i in range(len(symbols) - 1):
            rank = ranks.get((symbols[i], symbols[i + 1]))
            if rank is not None and (best_rank is None or rank < best_rank):
                best_i, best_rank = i, rank

        if best_i is None:  # no pair left that training ever merged
            return symbols

        symbols[best_i : best_i + 2] = [symbols[best_i] + symbols[best_i + 1]]
        if steps is not None:
            steps.append((list(symbols), best_i))  # remember every step, to draw it below


steps = []
encode_word("▁недопонимание", ranks, steps)
rows = [symbols for symbols, _ in steps]
token_chips(rows, strong=lambda row, col, _: col == steps[row][1], size=11)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/01/output-11.png" alt="Как из букв складывается «недопонимание», слияние за слиянием" loading="lazy">

В каждой строке одно слияние, и тёмным выделен символ, который только что появился. Последняя строка и есть токены слова.

Если повторять слияния по рангу, должна получиться точно такая же запись, как при обучении. Проверим это на всех словах обучающих данных:

```python
mismatches = []
for word, trained in segmentation.items():
    if encode_word("".join(word), ranks) != list(trained):
        mismatches.append(word)

assert not mismatches, mismatches[:5]
print("encoding reproduces the training segmentation for all", len(segmentation), "words")
```

<pre class="tfs-printed" markdown="0"><code>encoding reproduces the training segmentation for all 119567 words</code></pre>

Теперь можно кодировать целые предложения. Разбиваем текст на слова и каждое отдаём `encode_word`. А чтобы раскодировать, соединяем токены и возвращаем пробелы на место `▁`. Закодируем и раскодируем все валидационные данные, убедимся, что ничего не потерялось, и напечатаем токены нашего предложения:

```python
def encode(text):
    tokens = []
    for word in pretokenize(text):
        tokens.extend(encode_word(word, ranks))
    return tokens


def decode(tokens):
    text = "".join(tokens).replace("▁", " ")
    return text[1:]  # drop the space we added in front of the first word


for sentence in pd.concat([valid.en, valid.ru]):
    assert decode(encode(sentence)) == sentence

print(encode(RU_EXAMPLE))
```

<pre class="tfs-printed" markdown="0"><code>[&#x27;▁И&#x27;, &#x27;сс&#x27;, &#x27;ледо&#x27;, &#x27;ва&#x27;, &#x27;тель&#x27;, &#x27;ница&#x27;, &#x27;▁сказала&#x27;, &#x27;,&#x27;, &#x27;▁что&#x27;, &#x27;▁вы&#x27;, &#x27;мо&#x27;, &#x27;т&#x27;, &#x27;алась&#x27;, &#x27;.&#x27;]</code></pre>

### Какие части слов нашёл BPE {#what-the-merges-learned}

О приставках и суффиксах BPE никто не рассказывал. Некоторые он всё-таки нашёл, потому что частая морфема (значимая часть слова) заодно и частая строка:

```python
words = [
    "▁misunderstanding",
    "▁недопонимание",
    "▁исследовательница",
    "▁вымоталась",
    "▁researcher",
    "▁untranslatable",
]
segmented = [encode_word(word, ranks) for word in words]
token_chips(segmented, labels=[word[1:] for word in words], size=11)
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/01/output-12.png" alt="Шесть слов, разделённых на токены выученными слияниями." loading="lazy">

Местами кажется, что слова делил лингвист. Вот приставка `недо`, вот `ница`, с которой *исследователь* становится исследовательницей. А местами не кажется (`st` + `and`).

## 5. Рабочий токенизатор
{: id="5-the-production-tokenizer"}

Наш токенизатор легко читать, и считает он верно. Но для настоящего сервиса он слишком медленный. Да и ошибиться с ним легко: нормализация лежит в одной функции, разбиение в другой, и ничто не заставит сервер вызвать их точно так же, как при обучении.

Библиотека [`tokenizers`](https://huggingface.co/docs/tokenizers) от Hugging Face написана на Rust. Она хранит все эти шаги в одном объекте, который сохраняется одним файлом:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/01/ru/hf-tokenizer-light.png" width="760" alt="Токенизатор Hugging Face хранит все шаги в одном файле. Нормализатор, предварительное разбиение и модель BPE кодируют текст, декодер раскодирует; каждая часть заменяет одну функцию из урока, а всё вместе лежит в файле tokenizer.json." loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/01/ru/hf-tokenizer-dark.png" width="760" alt="Токенизатор Hugging Face хранит все шаги в одном файле. Нормализатор, предварительное разбиение и модель BPE кодируют текст, декодер раскодирует; каждая часть заменяет одну функцию из урока, а всё вместе лежит в файле tokenizer.json." loading="lazy">

Пять таких файлов вы уже скачали в первом разделе. Для нас главное, что в файл можно положить и нормализацию. Тогда и при обучении, и при оценке, и в работающем сервисе текст будет нормализован одинаково.

С неё и начнём. Правила те же, что и в `normalize`:

```python
hf_normalizer = normalizers.Sequence(
    [
        normalizers.NFKC(),
        normalizers.Replace(Regex(r"\p{Mn}"), ""),  # combining marks
        *[normalizers.Replace(fancy, plain) for fancy, plain in QUOTES.items()],
        normalizers.Replace(Regex(r"\s+-\s+"), " — "),
        normalizers.Replace(Regex(r"\s+"), " "),
        normalizers.Strip(),
    ]
)

print(hf_normalizer.normalize_str("Он сказал:   «Я не знаю» - и ушёл…"))
```

<pre class="tfs-printed" markdown="0"><code>Он сказал: &quot;Я не знаю&quot; — и ушёл...</code></pre>

Одного предложения мало. Сравним нормализатор с `normalize` на всех сырых предложениях, какие у нас есть:

```python
raw_sentences = pd.concat([train_raw.en, train_raw.ru, test_raw.en, test_raw.ru])

different = []
for sentence in raw_sentences:
    if hf_normalizer.normalize_str(sentence) != normalize(sentence):
        different.append(sentence)

assert not different, different[:5]
print("identical normalization on all", len(raw_sentences), "raw sentences")
```

<pre class="tfs-printed" markdown="0"><code>identical normalization on all 1156102 raw sentences</code></pre>

Дальше предварительное разбиение. Слова и знаки препинания разделяет то же регулярное выражение, а `Metaspace` превращает пробелы в `▁`. С нашей функцией нужно сравнить и его, потому что Python и библиотека на Rust по-разному решают, считать ли буквами комбинируемые знаки и подстрочные цифры. К счастью, нормализатор убирает их раньше.

```python
hf_pre_tokenizer = pre_tokenizers.Sequence(
    [
        pre_tokenizers.Split(Regex(r" ?\w+| ?[^\w\s]+"), behavior="isolated"),
        pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="never", split=False),
    ]
)


def hf_pretokenize(text):
    pieces = hf_pre_tokenizer.pre_tokenize_str(" " + text)  # (piece, position) pairs
    return [piece for piece, _ in pieces]


normalized_sentences = pd.concat([train.en, train.ru, valid.en, valid.ru, test.en, test.ru])
for sentence in normalized_sentences:
    assert hf_pretokenize(sentence) == pretokenize(sentence), sentence
print("identical pre-tokenization on all", len(normalized_sentences), "sentences")
```

<pre class="tfs-printed" markdown="0"><code>identical pre-tokenization on all 1109696 sentences</code></pre>

Ещё токенизатору нужны четыре служебных токена, они получат номера от 0 до 3. Модель обрабатывает предложения пачками, их называют батчами, и короткие предложения в батче приходится дополнять токеном `<pad>`. Токен `<unk>` стоит вместо символа, которого при обучении не было. А `<bos>` и `<eos>` отмечают начало и конец предложения.

GPT-2 начинает с байтов, и токен для незнакомых символов ей не нужен: байтами записывается что угодно. Мы начали с символов, поэтому без `<unk>` не обойтись. Эмодзи в нашем словаре нет, а иероглифов нашлось всего два. Зато ни одна буква у нас не делится пополам, и для переводчика между двумя языками это выгодно.

Обучим токенизатор на 16 000 токенов (откуда взялось это число, расскажу в разделе 6) и разделим им наше предложение:

```python
SPECIAL_TOKENS = ["<pad>", "<unk>", "<bos>", "<eos>"]


def build_tokenizer(vocab_size):
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.normalizer = normalizers.Sequence([hf_normalizer, normalizers.Prepend(" ")])
    tokenizer.pre_tokenizer = hf_pre_tokenizer
    tokenizer.decoder = decoders.Metaspace(
        replacement="▁", prepend_scheme="always", split=False
    )

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        min_frequency=2,  # ignore pairs seen only once
        show_progress=False,
    )
    tokenizer.train_from_iterator(list(train.en) + list(train.ru), trainer)
    return tokenizer


VOCAB_SIZE = 16_000

start = time.perf_counter()
tokenizer = build_tokenizer(VOCAB_SIZE)
seconds = round(time.perf_counter() - start, 1)
print("vocabulary of", tokenizer.get_vocab_size(), "trained in", seconds, "s")
print(tokenizer.encode(RU_EXAMPLE).tokens)
```

<pre class="tfs-printed" markdown="0"><code>vocabulary of 16000 trained in 19.3 s
[&#x27;▁И&#x27;, &#x27;сс&#x27;, &#x27;ледо&#x27;, &#x27;ватель&#x27;, &#x27;ница&#x27;, &#x27;▁сказала&#x27;, &#x27;,&#x27;, &#x27;▁что&#x27;, &#x27;▁вы&#x27;, &#x27;мот&#x27;, &#x27;алась&#x27;, &#x27;.&#x27;]</code></pre>

Библиотека на Rust за 19 секунд собрала словарь вдвое больше нашего. Да ещё и сама нормализовала и разбила на слова миллион предложений. Нашему коду понадобилось 15 секунд, но слова ему передали уже посчитанными.

Слияния должны совпасть везде, где одинаковы правила. А правила немного разные. Hugging Face иначе выбирает между одинаково частыми парами и пропускает пары, которые встретились всего один раз (`min_frequency=2`). Сравним первую тысячу:

```python
saved = json.loads(tokenizer.to_str())

hf_merges = []
for merge in saved["model"]["merges"]:
    if isinstance(merge, str):  # older versions of tokenizers store a merge as "a b"
        merge = merge.split(" ")
    hf_merges.append(tuple(merge))

shared = set(hf_merges[:1000]) & set(merges[:1000])
print(len(shared), "of the first 1000 merges are the same in both")

first_difference = 0
while hf_merges[first_difference] == merges[first_difference]:
    first_difference += 1
print("the lists first differ at merge", first_difference + 1)
print("Hugging Face merged", hf_merges[first_difference])
print("and we merged", merges[first_difference])
```

<pre class="tfs-printed" markdown="0"><code>998 of the first 1000 merges are the same in both
the lists first differ at merge 339
Hugging Face merged (&#x27;р&#x27;, &#x27;ы&#x27;)
and we merged (&#x27;▁го&#x27;, &#x27;вори&#x27;)</code></pre>

Совпали 998 из 1000. Посчитаем, как часто встречались обе пары в тот момент, когда программы впервые выбрали разное:

```python
earlier_ranks = {}
for rank, pair in enumerate(merges[:first_difference]):
    earlier_ranks[pair] = rank

corpus_at_that_step = {}
for word, freq in all_words.items():
    spelling = tuple(encode_word("".join(word), earlier_ranks))
    corpus_at_that_step[spelling] = freq

counts_then = pair_counts(corpus_at_that_step)
theirs, ours = hf_merges[first_difference], merges[first_difference]
print("Hugging Face's pair:", theirs, "occurred", counts_then[theirs], "times")
print("our pair:", ours, "occurred", counts_then[ours], "times")
```

<pre class="tfs-printed" markdown="0"><code>Hugging Face&#x27;s pair: (&#x27;р&#x27;, &#x27;ы&#x27;) occurred 11268 times
our pair: (&#x27;▁го&#x27;, &#x27;вори&#x27;) occurred 11268 times</code></pre>

Ничья, по 11 268 раз. Каждая программа выбрала пару по своему правилу.

Последняя проверка. Дадим токенизатору сырой, ненормализованный текст. После раскодирования должно вернуться нормализованное предложение:

```python
messy = "  Он сказал:   «Я не  знаю» - и ушёл…"
ids = tokenizer.encode(messy).ids

print(ids)
print(repr(tokenizer.decode(ids)))
assert tokenizer.decode(ids) == normalize(messy)
assert [tokenizer.token_to_id(token) for token in SPECIAL_TOKENS] == [0, 1, 2, 3]
```

<pre class="tfs-printed" markdown="0"><code>[466, 534, 29, 619, 185, 269, 664, 5, 557, 318, 2916, 4093]
&#x27;Он сказал: &quot;Я не знаю&quot; — и ушёл...&#x27;</code></pre>

## 6. Сколько нужно токенов
{: id="6-how-many-tokens"}

Почему токенов в словаре 16 000, если у GPT-4o их 200 000? Чем больше словарь, тем короче последовательности. Но и модель становится больше. Первым слоем в ней стоит *таблица эмбеддингов*, где у каждого токена есть свой выученный вектор:

<img class="tfs-figure tfs-light" src="/assets/posts/tfs/01/ru/embedding-light.png" width="760" alt="У каждого токена своя строка в таблице эмбеддингов. Номер токена выбирает строку, то есть вектор из d_model выученных чисел; всего в таблице |V| × d_model параметров" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/tfs/01/ru/embedding-dark.png" width="760" alt="У каждого токена своя строка в таблице эмбеддингов. Номер токена выбирает строку, то есть вектор из d_model выученных чисел; всего в таблице |V| × d_model параметров" loading="lazy">

Параметры — это числа, которые модель выучивает. В таблице их столько:

$$\text{параметры эмбеддингов} = \lvert\mathcal{V}\rvert \cdot d_{\text{model}},$$

где $$\lvert\mathcal{V}\rvert$$ — размер словаря, а $$d_{\text{model}}$$ длина вектора. Последний слой точно такого же размера, потому что на каждой выходной позиции модель оценивает все токены словаря. (Во втором уроке мы поставим на оба места одну и ту же таблицу.)

Большой словарь плох не только размером. Редкий токен почти не попадается модели при обучении, и его вектор в таблице остаётся недоученным.

Самый известный из таких токенов — <code markdown="0">&nbsp;SolidGoldMagikarp</code>. Так подписывался один пользователь Reddit. В текстах, по которым строили токенизатор GPT-2, это имя встречалось так часто, что получило собственный токен. А вот в тексты, на которых потом учили модели, оно, судя по всему, почти не попало.

В 2023 году [Рамблоу и Уоткинс](https://www.lesswrong.com/posts/aPeJE8bSo6rAFoLqg/solidgoldmagikarp-plus-prompt-generation) обнаружили, что модели GPT-3 с тем же токенизатором не могут даже повторить это слово и вместо него пишут что-нибудь постороннее. В словаре GPT-2 оно есть и сейчас:

```python
show_tokens(llm_tokenizers["GPT-2 (2019)"], [" SolidGoldMagikarp"])
```

<img class="tfs-output" src="/assets/posts/tfs/01/output-13.png" alt="SolidGoldMagikarp в словаре GPT-2 до сих пор один токен" loading="lazy">

Какой же размер выбрать? Посмотрим, сколько токенов в среднем уходит на валидационное предложение при разных размерах словаря и сколько параметров занимает таблица. Длина вектора у нашей модели будет $$d_{\text{model}} = 256$$.

```python
def tokens_per_sentence(tokenizer, sentences):
    encodings = tokenizer.encode_batch(list(sentences), add_special_tokens=False)
    lengths = [len(encoding.ids) for encoding in encodings]
    return np.mean(lengths)


D_MODEL = 256
VOCAB_SIZES = [2_000, 4_000, 8_000, 16_000, 32_000]

rows = []
for size in VOCAB_SIZES:
    candidate = build_tokenizer(size)
    rows.append(
        {
            "vocabulary": size,
            "embedding parameters": size * D_MODEL,
            "English tokens": tokens_per_sentence(candidate, valid.en),
            "Russian tokens": tokens_per_sentence(candidate, valid.ru),
        }
    )

sweep = pd.DataFrame(rows)
table(sweep)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">vocabulary</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">embedding parameters</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">English tokens</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">Russian tokens</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">512,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10.93</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">11.89</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1,024,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">9.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">10.11</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,048,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.96</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.80</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4,096,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.52</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.97</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">32,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8,192,000</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">8.27</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">7.43</td></tr></tbody></table></div>

На графике те же средние, пунктиром отмечен наш выбор:

```python
fig, ax = plt.subplots()
sizes = sweep.vocabulary
ax.plot(sizes, sweep["English tokens"], marker="o", color=COLORS["enc"], label="English")
ax.plot(sizes, sweep["Russian tokens"], marker="o", color=COLORS["dec"], label="Russian")
ax.axvline(VOCAB_SIZE, color=COLORS["muted"], linestyle=(0, (3, 3)), linewidth=1)

ax.set_xscale("log", base=2)
tick_labels = [f"{size // 1000}k" for size in sweep.vocabulary]
ax.set_xticks(sweep.vocabulary, tick_labels)
ax.set_xlabel("vocabulary size")
ax.set_ylabel("tokens per sentence")
ax.set_title("Diminishing returns of a bigger vocabulary")
ax.legend()
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/01/ru/output-14.png" alt="Чем больше словарь, тем меньше токенов экономит его удвоение." loading="lazy">

С каждым удвоением словаря токенов экономится всё меньше, а таблица каждый раз вырастает вдвое. Точной границы здесь нет. Шаг с 8000 до 16 000 сэкономил 0,44 токена на английском предложении и 0,83 на русском, и на нём я остановилась.

<p class="takeaway" markdown="1">Следующий шаг, до 32 000, сэкономил бы четверть токена на английском предложении и половину на русском. А параметров в таблице стало бы восемь миллионов вместо четырёх.</p>

Модели с миллиардами параметров могут позволить себе 200 000 токенов: по сравнению со всем остальным даже такая таблица невелика.

### И снова налог на токены {#the-token-tax-revisited}

Сравним наш токенизатор с пятью из первого раздела. Посчитаем токены на всех валидационных данных:

```python
contenders = dict(llm_tokenizers)
contenders["Ours (this lesson)"] = tokenizer

rows = []
for name, candidate in contenders.items():
    rows.append(
        {
            "model": name,
            "vocabulary": candidate.get_vocab_size(),
            "English": tokens_per_sentence(candidate, valid.en),
            "Russian": tokens_per_sentence(candidate, valid.ru),
        }
    )
validation_counts = pd.DataFrame(rows)
plot_token_counts(validation_counts, "Average tokens per validation sentence")
```

<img class="tfs-output" src="/assets/posts/tfs/01/ru/output-15.png" alt="На русском наш токенизатор тратит меньше всех токенов, на английском чуть больше остальных." loading="lazy">

<p class="takeaway" markdown="1">На русском нашему токенизатору нужно меньше токенов, чем любому другому на графике: в среднем 7,97 на предложение, а у GPT-4o 9,62. При этом словарь у него меньше в двенадцать раз.</p>

Мы что, обошли OpenAI? Нет. Наш токенизатор учился на таких же текстах и только на этих двух языках. А их токенизатор должен работать ещё с кодом, математикой и десятками других языков. На английском мы, кстати, немного хуже всех остальных: 16 000 токенов приходится делить между двумя языками.

И напоследок слово из первого раздела. Сверху его делит GPT-4o, снизу мы:

```python
gpt4o_ids = gpt4o.encode(" недопонимание").ids
gpt4o_pieces = [gpt4o.decode([token_id]) for token_id in gpt4o_ids]
our_pieces = tokenizer.encode("недопонимание").tokens

token_chips([gpt4o_pieces, our_pieces], labels=["GPT-4o", "ours"])
plt.show()
```

<img class="tfs-output" src="/assets/posts/tfs/01/ru/output-16.png" alt="Как делят «недопонимание» GPT-4o и наш токенизатор." loading="lazy">

Наш попал на обе границы, после `недо` и перед `ние`, и только основу разделил надвое. О грамматике он знает не больше, чем GPT-4o. Просто половина предложений, на которых он учился, русские.

### Сохраняем и публикуем {#save-and-publish}

Весь токенизатор помещается в одном JSON-файле. Сохраним его, загрузим обратно и проверим, что токены получаются те же:

```python
TOKENIZER_PATH = WORK_DIR / "tokenizer.json"
tokenizer.save(str(TOKENIZER_PATH))

reloaded = Tokenizer.from_file(str(TOKENIZER_PATH))
assert reloaded.encode(RU_EXAMPLE).ids == tokenizer.encode(RU_EXAMPLE).ids
```

Следующие уроки скачивают токенизатор и все три части данных с Hugging Face Hub, поэтому начать можно с любого. Хотите опубликовать свои? Запишите в переменную окружения `TFS_HUB_USER` имя пользователя на Hugging Face и добавьте ключ доступа (access token) с правом записи как секрет `HF_TOKEN`. В Kaggle для этого есть меню *Add-ons → Secrets*, в Colab значок ключа на боковой панели.

И данным, и токенизатору нужна карточка: что это, откуда взято и как сделано.

```python
DATASET_CARD = f"""---
license: cc-by-2.0
language: [en, ru]
task_categories: [translation]
---
# Tatoeba English–Russian, cleaned and split without leaks

Built in lesson 1 of the course "Transformers: from scratch to production":
https://github.com/mlsamurai/transformers-from-scratch

- train and validation: sentence-transformers/parallel-sentences-tatoeba (en-ru),
  revision `{TRAIN_REVISION[:7]}`
- test: Tatoeba Translation Challenge eng-rus test set (Tiedemann, 2020)
- NFKC normalization, combining marks removed, straight quotes, one dash
- training pairs sharing a sentence fingerprint with the test set removed
- validation split by connected components of the translation graph,
  so no sentence occurs in both

Sentences from [Tatoeba](https://tatoeba.org), CC BY 2.0 FR.

| split | pairs |
|---|---|
| train | {len(train)} |
| validation | {len(valid)} |
| test | {len(test)} |
"""
```

````python
TOKENIZER_CARD = f"""---
license: cc-by-2.0
language: [en, ru]
tags: [tokenizer, bpe]
datasets: [xmarva/tfs-tatoeba-en-ru]
---
# BPE tokenizer for English and Russian, {tokenizer.get_vocab_size()} tokens

Built in lesson 1 of the course "Transformers: from scratch to production":
https://github.com/mlsamurai/transformers-from-scratch

- byte-pair encoding over characters, trained with Hugging Face `tokenizers` on the training
  split of xmarva/tfs-tatoeba-en-ru, both languages together
- owns its normalization: NFKC, combining marks removed, straight quotes, one dash
- words keep the space in front of them as `▁`
- special tokens `<pad>`, `<unk>`, `<bos>`, `<eos>` with ids 0 to 3

```python
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

path = hf_hub_download("xmarva/tfs-bpe-en-ru-16k", "tokenizer.json")
tokenizer = Tokenizer.from_file(path)
```

Trained on sentences from [Tatoeba](https://tatoeba.org), CC BY 2.0 FR.
"""
````

Осталось всё это загрузить. Если имени и ключа нет, код просто напомнит, откуда возьмёт данные второй урок:

```python
HUB_USER = os.environ.get("TFS_HUB_USER")
hf_token = env.secret("HF_TOKEN")

if HUB_USER and hf_token:
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    data_repo = f"{HUB_USER}/tfs-tatoeba-en-ru"
    tokenizer_repo = f"{HUB_USER}/tfs-bpe-en-ru-16k"

    api.create_repo(data_repo, repo_type="dataset", exist_ok=True)
    for name in splits:
        api.upload_file(
            path_or_fileobj=str(DATA_DIR / f"{name}.parquet"),
            path_in_repo=f"data/{name}.parquet",
            repo_id=data_repo,
            repo_type="dataset",
        )
    api.upload_file(
        path_or_fileobj=DATASET_CARD.encode(),
        path_in_repo="README.md",
        repo_id=data_repo,
        repo_type="dataset",
    )

    api.create_repo(tokenizer_repo, exist_ok=True)
    api.upload_file(
        path_or_fileobj=str(TOKENIZER_PATH),
        path_in_repo="tokenizer.json",
        repo_id=tokenizer_repo,
    )
    api.upload_file(
        path_or_fileobj=TOKENIZER_CARD.encode(),
        path_in_repo="README.md",
        repo_id=tokenizer_repo,
    )
    print("published", data_repo, "and", tokenizer_repo)
else:
    print("not publishing; lesson 2 downloads the course's copies:")
    print("xmarva/tfs-tatoeba-en-ru and xmarva/tfs-bpe-en-ru-16k")
```

<pre class="tfs-printed" markdown="0"><code>not publishing; lesson 2 downloads the course&#x27;s copies:
xmarva/tfs-tatoeba-en-ru and xmarva/tfs-bpe-en-ru-16k</code></pre>

Во втором уроке построим модель, которая будет эти токены читать.

## Источники {#references}

1. {:#ref-1} Gage, P. (1994). A new algorithm for data compression. *The C Users Journal*, 12(2).
2. {:#ref-2} Sennrich, R., Haddow, B., Birch, A. (2016). [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909). ACL.
3. {:#ref-3} Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., Sutskever, I. (2019). [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). OpenAI. *О GPT-2 и его побайтовом BPE.*
4. {:#ref-4} Kudo, T., Richardson, J. (2018). [SentencePiece: A simple and language independent subword tokenizer and detokenizer](https://arxiv.org/abs/1808.06226). EMNLP.
5. {:#ref-5} Petrov, A., La Malfa, E., Torr, P., Bibi, A. (2023). [Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425). NeurIPS.
6. {:#ref-6} Rumbelow, J., Watkins, M. (2023). [SolidGoldMagikarp (plus, prompt generation)](https://www.lesswrong.com/posts/aPeJE8bSo6rAFoLqg/solidgoldmagikarp-plus-prompt-generation). LessWrong.
7. {:#ref-7} OpenAI (2023). [GPT-4 Technical Report](https://arxiv.org/abs/2303.08774). *О загрязнении данных рассказывает приложение C.*
8. {:#ref-8} Tiedemann, J. (2020). [The Tatoeba Translation Challenge](https://arxiv.org/abs/2010.06354). WMT.
9. {:#ref-9} Heaps, H. S. (1978). *Information Retrieval: Computational and Theoretical Aspects*. Academic Press.
10. {:#ref-10} [Unicode Standard Annex #15: Unicode Normalization Forms](https://unicode.org/reports/tr15/).
11. {:#ref-11} [tiktoken](https://github.com/openai/tiktoken), токенизаторы OpenAI, и [документация Hugging Face Tokenizers](https://huggingface.co/docs/tokenizers).
{: .tfs-refs}

{% endraw %}
