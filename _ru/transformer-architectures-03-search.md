---
layout: post
lang: ru
permalink: /ru/blog/2026/transformer-architectures-03-search/
title: "Семантический поиск с Sentence-BERT, кросс-энкодерами и ColBERT"
date: 2026-04-08 12:00:00
last_updated: 2026-11-02
description: "Пишем с нуля BM25, Sentence-BERT, кросс-энкодер и ColBERT, сверяем модели с настоящими весами и собираем поисковик по 64 000 статей о машинном обучении."
tags: [transformer-architectures, sentence-bert, colbert, embeddings, retrieval, search]
categories: machine-learning
thumbnail: /assets/posts/arch/03/ru/cover.png
og_image: https://modelsofmind.com/assets/posts/arch/03/ru/cover.png
stylesheets: [/assets/css/tfs-course.css]
toc: 
  beginning: true
---
{% raw %}

<p class="tfs-links"><strong>Архитектуры трансформеров от BERT до диффузии</strong> · урок 3 из 15 · <a href="/teaching/">все уроки</a> · <a href="https://www.kaggle.com/code/qmarva/transformer-architectures-03-embeddings-search">запустить в Kaggle</a> · <a href="https://colab.research.google.com/github/mlsamurai/transformer-architectures/blob/main/notebooks/colab/a03_search.ipynb">открыть в Colab</a> · <a href="https://github.com/mlsamurai/transformer-architectures">код на GitHub</a></p>

В 2019 году BERT читал по-английски лучше всех и при этом был одной из худших поисковых систем на свете. Спросите его, какие два предложения из 10 000 ближе всего по смыслу, и ему придётся прочесть каждую пару, а это «требует около 50 миллионов прогонов модели (~65 часов)».

Нильс Раймерс и Ирина Гуревич из Дармштадтского технического университета изменили одно: заставили BERT записывать прочитанное в один вектор на предложение, и сравнение двух текстов свелось к скалярному произведению. Тот же поиск стал занимать «около 5 секунд» <sup class="cite">[<a href="#ref-1" id="cite-1" data-ref="1" aria-label="Источник 1: Reimers, N., &amp; Gurevych, I. (2019). Sentence-BERT: sentence embeddings using Siamese BERT-networks. EMNLP-IJCNLP 2019.">1</a>]</sup>.

Их Sentence-BERT под разными именами стоит сегодня за большей частью поиска, с которым вы имеете дело. Он подбирает документы для RAG-систем, где языковая модель отвечает по найденному, предлагает «похожие статьи», ловит дубликаты и трудится в строке поиска на сайтах с документацией. Есть у него и соперники с совсем другими достоинствами и слабостями, а рядом стоит формула тридцатилетней давности, от которой никто из них не может позволить себе отмахнуться.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/03/ru/hero-light.png" width="760" alt="Оценить, подходит ли документ к запросу, можно тремя способами. Кросс-энкодер читает оба текста на одном входе и выдаёт оценку, и на каждую пару уходит полный прогон энкодера. Би-энкодер, то есть Sentence-BERT, превращает каждый текст отдельно в один вектор и сравнивает векторы по косинусу, поэтому документы можно закодировать до того, как придёт запрос. Позднее взаимодействие, то есть ColBERT, тоже кодирует тексты порознь, но хранит по вектору на токен и складывает лучшие совпадения для каждого токена запроса" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/03/ru/hero-dark.png" width="760" alt="Оценить, подходит ли документ к запросу, можно тремя способами. Кросс-энкодер читает оба текста на одном входе и выдаёт оценку, и на каждую пару уходит полный прогон энкодера. Би-энкодер, то есть Sentence-BERT, превращает каждый текст отдельно в один вектор и сравнивает векторы по косинусу, поэтому документы можно закодировать до того, как придёт запрос. Позднее взаимодействие, то есть ColBERT, тоже кодирует тексты порознь, но хранит по вектору на токен и складывает лучшие совпадения для каждого токена запроса" loading="lazy">

В этом уроке мы запрограммируем все три способа, сверим каждый с настоящими весами и столкнём их на задаче, где хороший поиск легко отличить от плохого: находить статьи о машинном обучении по вопросам, которые исследователи задают на самом деле.

**Что мы сделаем**

1. Напишем BM25, формулу, которую до сих пор обязан обойти любой нейросетевой поиск, и узнаем, далеко ли можно уехать, просто считая слова.
2. Увидим, почему собственные векторы энкодера для поиска бесполезны, и исправим это так же, как Sentence-BERT: обучим би-энкодер, которому неправильными ответами служат соседи по батчу, на одних только заголовках и аннотациях самих статей.
3. Загрузим в тот же код самую скачиваемую модель на Hugging Face Hub, выясним, что можно купить за миллиард обучающих пар, и за десять минут приспособим её к нашему корпусу.
4. Напишем переранжировщик на основе кросс-энкодера и позднее взаимодействие ColBERT и сверим оба с настоящими весами.
5. Соберём из этих деталей поисковик и измерим, сколько каждая прибавляет качества и сколько требует времени и памяти.

**Что понадобится**: видеокарта. В Kaggle её включают через *Settings → Accelerator → GPU*, в Colab через *Runtime → Change runtime type → T4 GPU*. Ноутбук скачивает пять небольших энкодеров, а с ними заголовки и аннотации 64 000 статей, и обучает два энкодера по десять минут каждый. На T4 всё вместе занимает около 45 минут.

## Подготовка
{: id="setup"}

Маленький вспомогательный пакет `tfs` рисует графики и плашки с токенами и знает, где запущен ноутбук, в Kaggle, в Colab или у вас на компьютере. Всё, чему учит урок, написано в самом ноутбуке.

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
import re
import string
import time
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from IPython.display import display
from safetensors.torch import load_file
from tfs.viz import bars, heatmap
from transformers import AutoTokenizer
# the reference implementations, for the checks
from transformers import AutoModelForSequenceClassification, BertModel

SMOKE = env.smoke()  # CI runs the lesson on a small slice; you run it in full
device = "cuda" if torch.cuda.is_available() else "cpu"
assert device == "cuda" or SMOKE, "This lesson encodes 58,000 papers six times: use a GPU."
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
half = torch.float16 if device == "cuda" else torch.float32  # what indexes are stored in
```

<pre class="tfs-printed" markdown="0"><code>GPU: Tesla T4</code></pre>

## 1. Задача, в которой 597 вопросов и 64 183 статьи
{: id="1-the-task-597-questions-64183-papers"}

Тест LitSearch собрали в Принстоне, подражая тому, как исследователи ищут статьи <sup class="cite">[<a href="#ref-2" id="cite-2" data-ref="2" aria-label="Источник 2: Ajith, A., Xia, M., Chevalier, A., Goyal, T., Chen, D., &amp; Gao, T. (2024). LitSearch: a retrieval benchmark for scientific literature search. EMNLP 2024.">2</a>]</sup>. Часть из 597 вопросов написала GPT-4 по абзацам настоящих статей, в которых цитируют другие работы, и каждый такой вопрос просит найти процитированную. Остальные придумали авторы статей с конференций ACL 2023 и ICLR 2024, и спрашивают они о собственных работах.

Каждый вопрос создатели теста проверили вручную. Искать предстоит среди 64 183 статей из ACL Anthology, архива работ по обработке языка, и с конференции ICLR, а верным ответом на каждый вопрос служит одна статья или несколько.

Льстить никому этот тест не собирался. В статье о нём поиск Google и инструменты для исследователей уступили лучшему нейросетевому поиску «до 32 пунктов полноты» (что это за мера, расскажем чуть ниже).

В файлах корпуса лежат и полные тексты всех статей, больше гигабайта. Нам нужны только заголовки и аннотации, а формат Parquet хранит каждый столбец отдельно, поэтому прямо с Hugging Face Hub мы прочтём всего три столбца (в третьем номер статьи), около 35 МБ вместо 1,2 ГБ.

```python
LITSEARCH = "hf://datasets/princeton-nlp/LitSearch/"
queries = pd.read_parquet(LITSEARCH + "query/full-00000-of-00001.parquet")
shards = [pd.read_parquet(LITSEARCH + f"corpus_clean/full-{k:05d}-of-00006.parquet",
                          columns=["corpusid", "title", "abstract"])
          for k in range(1 if SMOKE else 6)]
papers = pd.concat(shards, ignore_index=True)
print(f"{len(queries)} questions, {len(papers):,} papers")

has_text = (papers["title"].str.len() > 0) | (papers["abstract"].str.len() > 0)
print(f"{(~has_text).sum():,} papers have neither a title nor an abstract: we drop them")
papers = papers[has_text].reset_index(drop=True)
if SMOKE:  # a small corpus that still holds the answers to a few questions
    wanted = {i for ids in queries["corpusids"] for i in ids}
    keep = papers["corpusid"].isin(wanted) | (papers.index < 600)
    papers = papers[keep].reset_index(drop=True)

titles = papers["title"].str.strip().tolist()
texts = [f"{t}. {a}" if t and a else t or a
         for t, a in zip(titles, papers["abstract"].str.strip())]
row_of = {paper: i for i, paper in enumerate(papers["corpusid"])}
queries["gold"] = [[row_of[i] for i in ids if i in row_of] for ids in queries["corpusids"]]
queries = queries[queries["gold"].map(len) > 0].reset_index(drop=True)
if SMOKE:
    queries = queries.head(24)
questions, gold = queries["query"].tolist(), queries["gold"].tolist()
print(f"{len(questions)} questions keep at least one paper to find, among {len(texts):,}")
```

<pre class="tfs-printed" markdown="0"><code>597 questions, 64,183 papers
6,197 papers have neither a title nor an abstract: we drop them
593 questions keep at least one paper to find, among 57,986</code></pre>

Вот несколько вопросов и статьи, которые по ним надо найти:

```python
examples = queries.groupby("query_set").head(1)
table(pd.DataFrame({"question": examples["query"],
                    "the paper it wants": [titles[g[0]] for g in examples["gold"]],
                    "set": examples["query_set"]}))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">the paper it wants</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">set</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Are there any research papers on methods to compress large-scale language models using task-agnostic knowledge distillation techniques?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">TinyBERT: Distilling BERT for Natural Language Understanding</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">inline_acl</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">*Could you suggest a dataset with legally or ethically contentious content, and labels for acceptable and non-acceptable questions.</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">SQUARE: A Large-Scale Dataset of Sensitive Questions and Acceptable Responses Created Through Human-Machine Collaboration</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">inline_nonacl</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Are there any examples of using dense phrase retrieval systems in the automatic curation of entity dictionaries?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Automatic Creation of Named Entity Recognition Datasets by Querying Phrase Representations</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">manual_acl</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Can we reduce visual tokens in vision transformers right from the beginning?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">SparseFormer: Sparse Visual Recognition via Limited Latent Tokens</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">manual_iclr</td></tr></tbody></table></div>

Вопросы звучат так, будто их задал коллега, встретив вас в коридоре. Попадаются очень точные: «Есть ли статья, где большие языковые модели применяют к зрительным прогрессивным матрицам Равена?» Попадаются и настолько широкие, что верных ответов у них несколько, и такие LitSearch помечает `specificity = 0`.

Заголовки остались в корпусе такими, какими их вытащили из PDF, то сплошь заглавными буквами, то с шапкой конференции впереди. Настоящие корпуса так и выглядят.

LitSearch оценивает поисковик по полноте, **recall@k**. Она показывает, какая доля статей, нужных для ответа на вопрос, нашлась среди первых *k* результатов.

Большинству вопросов нужна ровно одна статья, поэтому recall@5 почти совпадает с тем, как часто нужная статья видна на первом экране. Рядом с ней будем записывать, во что обходится каждый способ: сколько миллисекунд уходит на вопрос и сколько места занимает индекс.

```python
results = []


def evaluate(name, scores, seconds, index_bytes):
    """Recall@5 and @20, from the score of every paper for every question."""
    top = torch.as_tensor(scores).topk(20, dim=1).indices.cpu().numpy()
    row = {"method": name}
    for k in (5, 20):
        found = [len(set(g) & set(t[:k])) / len(g) for g, t in zip(gold, top)]
        row[f"recall@{k}"] = np.mean(found)
    row["ms per question"] = 1000 * seconds / len(questions)
    row["index, MB"] = index_bytes / 1e6
    results.append(row)
    return table(pd.DataFrame([row]))
```

## 2. BM25, или как считать слова с умом
{: id="2-bm25-counting-words-carefully"}

Пока нейросетей в поиске не было, документ оценивали по словам, которые есть и в нём, и в запросе. Большинство поисковых систем сошлось на формуле **BM25** из системы Okapi, которую Стивен Робертсон строил в 1990-х в Лондонском городском университете. В отчёте для конференции TREC-3 о её рождении сказано без всяких церемоний: «по сути, мы соединили BM11 и BM15 в одну функцию BM25» <sup class="cite">[<a href="#ref-3" id="cite-3" data-ref="3" aria-label="Источник 3: Robertson, S. E., Walker, S., Jones, S., Hancock-Beaulieu, M., &amp; Gatford, M. (1995). Okapi at TREC-3. The Third Text REtrieval Conference (TREC-3), NIST SP 500-226.">3</a>]</sup>.

Прошло тридцать лет, а Lucene, Elasticsearch и OpenSearch по умолчанию ранжируют документы по ней, и в каждой статье о поиске сравнение начинают с неё. Для запроса $$q$$ и документа $$d$$ она выглядит так:

$$\text{BM25}(q, d) = \sum_{w \in q} \text{IDF}(w) \cdot
\frac{f(w, d)\,(k_1 + 1)}{f(w, d) + k_1 \left(1 - b + b\,\frac{|d|}{\text{avgdl}}\right)},
\qquad \text{IDF}(w) = \ln\left(1 + \frac{N - n(w) + 0{,}5}{n(w) + 0{,}5}\right)$$

Здесь $$f(w, d)$$ показывает, сколько раз слово встретилось в документе, $$\lvert d \rvert$$ обозначает длину документа в словах, а avgdl среднюю длину, $$N$$ равно числу документов, а $$n(w)$$ числу тех из них, где это слово есть.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/03/ru/bm25-light.png" width="760" alt="BM25 складывает оценку по словам запроса, и у каждого слова три множителя. Первый говорит, редко ли слово встречается в коллекции (IDF, обратная частота документа). Второй учитывает повторы в документе, и каждый следующий стоит меньше предыдущего, за это отвечает k1. Третий сравнивает длину документа со средней, им управляет b, чтобы длинные документы не побеждали простым повторением" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/03/ru/bm25-dark.png" width="760" alt="BM25 складывает оценку по словам запроса, и у каждого слова три множителя. Первый говорит, редко ли слово встречается в коллекции (IDF, обратная частота документа). Второй учитывает повторы в документе, и каждый следующий стоит меньше предыдущего, за это отвечает k1. Третий сравнивает длину документа со средней, им управляет b, чтобы длинные документы не побеждали простым повторением" loading="lazy">

За всеми тремя множителями стоит обыкновенный здравый смысл. Редкое слово говорит больше, чем частое. Второе появление слова кое-что значит, двадцатое почти ничего не прибавляет.

Длинная аннотация упоминает больше слов просто потому, что она длинная, и за те же баллы должна упоминать их чаще. Считать всё это помогает **инвертированный индекс** (inverted index), где для каждого слова записано, в каких документах оно есть и сколько раз. Поэтому запрос трогает только те документы, в которых нашлось хотя бы одно его слово.

```python
STOP = set("""a an and are as at be been by can for from has have in into is it its
of on or our such than that the their these they this to using was we were which
with""".split())


def words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


class BM25:
    def __init__(self, texts, k1=1.2, b=0.75):
        self.k1 = k1
        postings = defaultdict(list)
        self.lengths = np.zeros(len(texts), dtype=np.float32)
        for doc, text in enumerate(texts):
            counts = Counter(words(text))
            self.lengths[doc] = sum(counts.values())
            for word, count in counts.items():
                postings[word].append((doc, count))
        self.index = {}
        for w, p in postings.items():
            docs, counts = zip(*p)
            self.index[w] = (np.array(docs), np.array(counts, dtype=np.float32))
        n = len(texts)
        self.idf = {w: math.log(1 + (n - len(d) + 0.5) / (len(d) + 0.5))
                    for w, (d, _) in self.index.items()}
        # the length part of the denominator, the same for every query
        self.norm = k1 * (1 - b + b * self.lengths / self.lengths.mean())

    def scores(self, query):
        out = np.zeros(len(self.lengths), dtype=np.float32)
        for w in set(words(query)):
            if w in self.index:
                docs, f = self.index[w]
                out[docs] += self.idf[w] * f * (self.k1 + 1) / (f + self.norm[docs])
        return out


start = time.time()
bm25 = BM25(texts)
postings = sum(len(docs) for docs, _ in bm25.index.values())
print(f"index: {len(bm25.index):,} words, {postings:,} postings, "
      f"built in {time.time() - start:.0f} s")
```

<pre class="tfs-printed" markdown="0"><code>index: 107,892 words, 4,346,702 postings, built in 9 s</code></pre>

Вот что BM25 считает важным в первом вопросе. Слова вроде *methods* («методы») и *models* («модели») встречаются в тысячах аннотаций и весят мало, а *distillation* («дистилляция») и *agnostic* (кусочек выражения *task-agnostic*, «независимый от задачи») редки, и запрос держится на них.

```python
query = questions[0]
weights = {w: bm25.idf.get(w, 0.0) for w in dict.fromkeys(words(query))}
bars(dict(sorted(weights.items(), key=lambda kv: -kv[1])), fmt="{:.1f}",
     title="IDF of each word of the first question")
plt.show()

fig, ax = plt.subplots(figsize=(6.4, 3.4))
f = np.arange(0, 21)
for ratio, color in [(0.5, COLORS["enc"]), (1.0, COLORS["att"]), (2.0, COLORS["dec"])]:
    norm = 1.2 * (1 - 0.75 + 0.75 * ratio)
    ax.plot(f, f * 2.2 / (f + norm), color=color, marker="o", ms=3,
            label=f"document {ratio:g}× the average length")
ax.set_xlabel("occurrences of the word in the document")
ax.set_ylabel("multiplier of the word's IDF")
ax.set_title("Diminishing returns for repetition, a handicap for length")
ax.legend()
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/03/ru/output-01.png" alt="Редкие слова первого вопроса весят в несколько раз больше частых. Длина полосы показывает IDF слова: у compress 6,3, у distillation 4,9, у agnostic 4,8, а у task, models и language немногим больше единицы" loading="lazy">

<img class="tfs-output" src="/assets/posts/arch/03/ru/output-02.png" alt="Каждый следующий повтор слова прибавляет к оценке меньше предыдущего. По горизонтали отложено, сколько раз слово встретилось в документе, по вертикали множитель при его IDF. Чем длиннее документ, тем ниже лежит кривая, и ни одна не поднимается выше 2,2" loading="lazy">

Выше $$k_1 + 1 = 2{,}2$$ множитель не поднимется, сколько бы раз слово ни повторилось, а документу вдвое длиннее среднего придётся повторить слово почти вдвое чаще, чтобы получить те же баллы. Теперь сам поиск:

```python
start = time.time()
bm25_scores = torch.from_numpy(np.stack([bm25.scores(q) for q in questions]))
evaluate("BM25", bm25_scores, time.time() - start, postings * 8)  # int32 id + float32 count
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BM25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.45</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.03</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34.77</td></tr></tbody></table></div>

<p class="takeaway" markdown="1">Без обучения, без видеокарты и всего с двумя параметрами BM25 ставит нужную статью в первую пятёрку почти для половины вопросов: recall@5 равна 0,45.</p>

Это число предстоит обойти каждой модели, о которой пойдёт речь ниже. Им же удобно отвечать тем, кто уверяет, что поиск по ключевым словам умер.

## 3. Собственные векторы энкодера сбились в узкий конус
{: id="3-an-encoders-own-vectors-a-crowd-in-a-narrow-cone"}

Самый очевидный способ сделать из энкодера поисковик такой: усреднить векторы, которые он вычислил для токенов текста, и сравнивать эти средние по косинусу.

Раймерс и Гуревич испытали его на BERT и обнаружили, что «эмбеддинги предложений получаются довольно плохие, часто хуже, чем усреднённые эмбеддинги GloVe». В их тестах на смысловое сходство усреднённые векторы BERT набрали 54,8 балла, вектор `[CLS]` всего 29,2, а простое среднее векторов слов GloVe, известных с 2014 года, целых 61,3. Посмотрим, почему так.

Возьмём **MiniLM-L6**, маленький энкодер с архитектурой BERT. В Microsoft дистилляцией из модели покрупнее получили MiniLM, у которой 12 слоёв шириной 384 <sup class="cite">[<a href="#ref-4" id="cite-4" data-ref="4" aria-label="Источник 4: Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., &amp; Zhou, M. (2020). MiniLM: deep self-attention distillation for task-agnostic compression of pre-trained transformers. NeurIPS 2020.">4</a>]</sup>, а Нильс Раймерс, тот самый, урезал её до шести слоёв, оставив каждый второй.

Параметров в этой модели впятеро меньше, чем в BERT-base, и именно с неё, как мы увидим в разделе 5, начиналась самая популярная модель эмбеддингов. Наш BERT из прошлых уроков загружает её без переделок, надо только научить его принимать номера сегментов, которые понадобятся кросс-энкодеру из раздела 6.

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


class Layer(nn.Module):
    def __init__(self, config):
        super().__init__()
        d, eps = config["hidden_size"], config["layer_norm_eps"]
        self.heads = config["num_attention_heads"]
        self.q, self.k, self.v, self.out = (nn.Linear(d, d) for _ in range(4))
        self.norm1 = nn.LayerNorm(d, eps=eps)
        self.up = nn.Linear(d, config["intermediate_size"])
        self.down = nn.Linear(config["intermediate_size"], d)
        self.norm2 = nn.LayerNorm(d, eps=eps)
        self.dropout = nn.Dropout(config["hidden_dropout_prob"])

    def split(self, x):
        batch, length, d = x.shape
        return x.view(batch, length, self.heads, d // self.heads).transpose(1, 2)

    def forward(self, x, padding):
        q, k, v = self.split(self.q(x)), self.split(self.k(x)), self.split(self.v(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        lowest = torch.finfo(scores.dtype).min  # not -inf: a row of -inf turns into NaN
        scores = scores.masked_fill(padding[:, None, None, :], lowest)
        y = (self.dropout(scores.softmax(dim=-1)) @ v).transpose(1, 2).reshape(x.shape)
        x = self.norm1(x + self.dropout(self.out(y)))
        return self.norm2(x + self.dropout(self.down(F.gelu(self.up(x)))))


class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embeddings = Embeddings(config)
        n_layers = config["num_hidden_layers"]
        self.layers = nn.ModuleList(Layer(config) for _ in range(n_layers))
        self.dim = config["hidden_size"]

    def forward(self, ids, padding, segments=None):
        segments = torch.zeros_like(ids) if segments is None else segments
        x = self.embeddings(ids, segments)
        for layer in self.layers:
            x = layer(x, padding)
        return x
```

Внутри каждой модели этого урока сидит BERT, и тензоры у них называются одинаково, разве что иногда с приставкой `bert.` впереди. Поэтому хватит одного загрузчика на всех. Всё, что лежит в чекпойнте помимо энкодера, будь то пулер, классификатор или проекция ColBERT, он вернёт отдельно.

```python
PARTS = {"q": "attention.self.query", "k": "attention.self.key",
         "v": "attention.self.value", "out": "attention.output.dense",
         "norm1": "attention.output.LayerNorm", "up": "intermediate.dense",
         "down": "output.dense", "norm2": "output.LayerNorm"}


def bert_names(config):
    names = {"embeddings.words.weight": "embeddings.word_embeddings.weight",
             "embeddings.positions.weight": "embeddings.position_embeddings.weight",
             "embeddings.segments.weight": "embeddings.token_type_embeddings.weight",
             "embeddings.norm.weight": "embeddings.LayerNorm.weight",
             "embeddings.norm.bias": "embeddings.LayerNorm.bias"}
    for i in range(config["num_hidden_layers"]):
        for ours, theirs in PARTS.items():
            for p in ("weight", "bias"):
                names[f"layers.{i}.{ours}.{p}"] = f"encoder.layer.{i}.{theirs}.{p}"
    return names


def load_encoder(repo, file="model.safetensors"):
    with open(hf_hub_download(repo, "config.json")) as f:
        config = json.load(f)
    path = hf_hub_download(repo, file)
    if file.endswith(".safetensors"):
        weights = load_file(path)
    else:
        weights = torch.load(path, map_location="cpu", weights_only=True)
    prefix = "bert." if "bert.embeddings.word_embeddings.weight" in weights else ""
    encoder = Encoder(config)
    names = bert_names(config)
    encoder.load_state_dict({ours: weights[prefix + t] for ours, t in names.items()})
    used = {prefix + theirs for theirs in names.values()}
    extra = {k.removeprefix(prefix): v for k, v in weights.items()
             if k not in used and not k.endswith("position_ids")}
    return encoder.to(device).eval(), extra


BASE = "nreimers/MiniLM-L6-H384-uncased"
base, _ = load_encoder(BASE, "pytorch_model.bin")
tokenizer = AutoTokenizer.from_pretrained(BASE)
print(f"{sum(p.numel() for p in base.parameters()) / 1e6:.1f}M parameters")
```

<pre class="tfs-printed" markdown="0"><code>22.6M parameters</code></pre>

**Эмбеддингом** текста называют один вектор на весь текст. Мы получим его усреднением (**mean pooling**): найдём среднее векторов токенов, пропуская дополнение (padding), и приведём его к единичной длине, чтобы скалярное произведение двух эмбеддингов сразу давало их косинус.

Перед нарезкой на батчи статьи отсортированы по длине. Тогда в батч попадают тексты почти одинаковой длины, заполнителей нужно мало, и кодирование идёт примерно вдвое быстрее.

```python
def pool(hidden, padding, how):
    if how == "cls":
        return hidden[:, 0]
    keep = (~padding).unsqueeze(-1).to(hidden.dtype)
    return (hidden * keep).sum(1) / keep.sum(1)


@torch.no_grad()
def embed(encoder, texts, max_length, how="mean", prefix="", batch_size=128, tok=None):
    tok = tok or tokenizer
    order = np.argsort([-len(t) for t in texts])
    out = torch.empty(len(texts), encoder.dim, device=device)
    for start in range(0, len(texts), batch_size):
        rows = order[start:start + batch_size]
        batch = tok([prefix + texts[i] for i in rows], padding=True, truncation=True,
                    max_length=max_length, return_tensors="pt").to(device)
        padding = batch["attention_mask"] == 0
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            hidden = encoder(batch["input_ids"], padding)
        vectors = pool(hidden.float(), padding, how)
        out[torch.as_tensor(rows, device=device)] = F.normalize(vectors, dim=-1)
    return out


def dense_search(name, encoder, how="mean", prefix="", tok=None):
    """Encode the corpus once, then every question, and score all papers by cosine."""
    docs = embed(encoder, texts, 256, how, tok=tok)
    start = time.time()
    found = embed(encoder, questions, 64, how, prefix, tok=tok) @ docs.T
    if device == "cuda":
        torch.cuda.synchronize()
    display(evaluate(name, found, time.time() - start, docs.numel() * 2))  # as float16
    return docs, found


start = time.time()
base_docs, base_scores = dense_search("MiniLM-L6, as pre-trained", base)
print(f"{len(texts):,} papers encoded in {time.time() - start:.0f} s")
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MiniLM-L6, as pre-trained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.53</td></tr></tbody></table></div>

<pre class="tfs-printed" markdown="0"><code>57,986 papers encoded in 105 s</code></pre>

Полнота нулевая даже в первой двадцатке: из 593 вопросов свою статью не нашёл практически ни один. Почему, видно по гистограмме, где косинусы случайных пар статей стоят рядом с косинусами вопросов и статей, которые по ним надо найти.

```python
def cosines(docs, found, n=4000):
    rng = torch.Generator().manual_seed(SEED)
    pairs = torch.randint(0, len(docs), (n, 2), generator=rng).to(device)
    random_pairs = (docs[pairs[:, 0]] * docs[pairs[:, 1]]).sum(1).cpu()
    right = torch.stack([found[i, wanted[0]] for i, wanted in enumerate(gold)]).cpu()
    return random_pairs, right


def cosine_histogram(ax, docs, found, title):
    random_pairs, right = cosines(docs, found)
    bins = np.linspace(-0.2, 1.0, 61)
    ax.hist(random_pairs, bins=bins, density=True, color=COLORS["line"], alpha=0.9,
            label="two random papers")
    ax.hist(right, bins=bins, density=True, color=COLORS["enc"], alpha=0.75,
            label="a question and its paper")
    ax.set_title(title)
    ax.set_xlabel("cosine")
    ax.set_yticks([])


fig, ax = plt.subplots(figsize=(6.4, 3.2))
cosine_histogram(ax, base_docs, base_scores, "MiniLM-L6 as pre-trained: all alike")
ax.legend(loc="upper left")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/03/ru/output-03.png" alt="Для MiniLM-L6 сразу после предобучения все тексты на одно лицо. У двух случайных статей косинус около 0,95, у вопроса и нужной ему статьи около 0,85, и оба холмика жмутся к правому краю шкалы" loading="lazy">

У двух случайных аннотаций косинус около 0,95, а у вопроса и статьи, которую он ищет, всего около 0,85.

По меркам этой модели вопрос отстоит от собственного ответа дальше, чем одна случайная аннотация от другой. О том, аннотация перед нами или вопрос, её векторы кричат куда громче, чем о содержании самого текста.

И все они сбились в кучу. В работе [Ethayarajh (2019)](https://arxiv.org/abs/1909.00512) то же самое обнаружилось почти в каждом слое BERT, ELMo и GPT-2: их представления **анизотропны**, то есть «занимают в векторном пространстве узкий конус», вместо того чтобы разойтись по всем направлениям.

Что же такая модель находит? Вот статьи, которые чаще всего попадают у неё в первую пятёрку:

```python
top5 = base_scores.topk(5, dim=1).indices
n_papers = top5.unique().numel()
print(f"{n_papers} different papers fill the top five of {len(questions)} questions")
for paper, count in Counter(top5.flatten().tolist()).most_common(3):
    name = re.sub(r"\s+", " ", titles[paper] or "(no title) " + texts[paper])
    print(f"{count:>4} questions get: {name[:72]}")
```

<pre class="tfs-printed" markdown="0"><code>556 different papers fill the top five of 593 questions
  82 questions get: Why Neural Translations are the Right Length
  79 questions get: (no title) We detail methods for entity span identification and entity c
  70 questions get: Can language models capture syntactic associations without surface cues?</code></pre>

Пятёрки у большинства вопросов разные, но несколько статей всплывают повсюду. *Why Neural Translations are the Right Length* («Почему у нейросетевых переводов правильная длина») вошла в пятёрку лучших ответов на 82 вопроса из 593, о чём бы в них ни спрашивали. Такие точки сидят недалеко от середины толпы и близки ко всем сразу. Специалисты по поиску называют их **хабами** (hubs).

<div class="callout callout-key" markdown="1">
<p class="callout-label">Главное</p>

Пока модель училась угадывать спрятанные слова, никто не просил её сближать тексты, похожие по смыслу, и разводить остальные. Её векторы хорошо служат следующему слою, но сравнивать их друг с другом бесполезно. Чтобы энкодер умел сравнивать, сравнению его и надо учить.
</div>

## 4. Sentence-BERT учит энкодер сравнивать
{: id="4-sentence-bert-teaching-an-encoder-to-compare"}

Устроен Sentence-BERT просто: один энкодер применяют к каждому тексту отдельно, а сверху стоит усреднение. Такую модель называют **би-энкодером** (в статье она зовётся сиамской). Вся новизна в обучении. В 2019 году Sentence-BERT учился на парах предложений из наборов SNLI и MultiNLI, где люди отметили, следует ли второе предложение из первого, противоречит ему или ни то ни другое.

Сегодня принято **контрастивное обучение с отрицательными примерами из того же батча** (in-batch negatives). Разметка ему не нужна вовсе, хватает пар текстов, которые подходят друг другу, вроде вопроса с ответом или заголовка с аннотацией.

Создатели Smart Reply, подсказок для ответа на письма в почте Google, уложили суть в одну фразу: «мы используем ответы из других примеров обучающего батча … как отрицательные» <sup class="cite">[<a href="#ref-5" id="cite-5" data-ref="5" aria-label="Источник 5: Henderson, M., Al-Rfou, R., Strope, B., Sung, Y., Lukács, L., Guo, R., Kumar, S., Miklos, B., &amp; Kurzweil, R. (2017). Efficient natural language response suggestion for Smart Reply. arXiv:1705.00652.">5</a>]</sup>. А после работы Dense Passage Retrieval этот приём стал в поиске стандартным <sup class="cite">[<a href="#ref-6" id="cite-6" data-ref="6" aria-label="Источник 6: Karpukhin, V., Oğuz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., &amp; Yih, W. (2020). Dense passage retrieval for open-domain question answering. EMNLP 2020.">6</a>]</sup>.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/03/ru/inbatch-light.png" width="760" alt="Неправильными ответами для каждого заголовка служат чужие аннотации из того же батча. В батче заголовки и аннотации четырёх статей, и каждый заголовок сравнивают с каждой аннотацией. Верные пары стоят на диагонали, поэтому функция потерь считает перекрёстную энтропию по каждой строке матрицы сходства" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/03/ru/inbatch-dark.png" width="760" alt="Неправильными ответами для каждого заголовка служат чужие аннотации из того же батча. В батче заголовки и аннотации четырёх статей, и каждый заголовок сравнивают с каждой аннотацией. Верные пары стоят на диагонали, поэтому функция потерь считает перекрёстную энтропию по каждой строке матрицы сходства" loading="lazy">

В батче $$B$$ пар $$(t_i, a_i)$$. Каждый заголовок сравнивают с каждой аннотацией, и функция потерь требует, чтобы из $$B$$ аннотаций он выбрал свою, то есть перед нами классификация на $$B$$ классов:

$$\mathcal{L} = -\frac{1}{B} \sum_{i=1}^{B} \log
\frac{\exp\left(s \cdot \cos(t_i, a_i)\right)}{\sum_{j=1}^{B} \exp\left(s \cdot \cos(t_i, a_j)\right)}$$

Имён у этой функции потерь много: InfoNCE <sup class="cite">[<a href="#ref-7" id="cite-7" data-ref="7" aria-label="Источник 7: van den Oord, A., Li, Y., &amp; Vinyals, O. (2018). Representation learning with contrastive predictive coding. arXiv:1807.03748.">7</a>]</sup>, multiple negatives ranking loss, NT-Xent. Масштаб $$s = 20$$, то есть температуру 0,05, библиотека sentence-transformers берёт по умолчанию. Косинусы лежат в отрезке $$[-1, 1]$$, и без масштаба softmax по ним вышел бы почти плоским.

Парами у нас служат заголовки и аннотации самого корпуса, и в этом вся практическая соль. Ни один вопрос LitSearch в обучение не идёт, только статьи, среди которых мы собираемся искать.

<div class="callout" markdown="1">
<p class="callout-label">На практике</p>

У компании, которой нужен поиск по собственным документам, редко найдутся тысячи размеченных запросов. Зато документы есть всегда, а у документов есть строение: заголовки и тексты, вопросы и ответы в службе поддержки, описание функции (docstring) и её код.
</div>

```python
both = [i for i, (t, a) in enumerate(zip(titles, papers["abstract"])) if t and a.strip()]
pairs = [(titles[i], papers["abstract"][i]) for i in both]
BATCH, EPOCHS = (16, 1) if SMOKE else (128, 2)
steps = EPOCHS * (len(pairs) // BATCH)
if SMOKE:
    steps = 6
print(f"{len(pairs):,} title–abstract pairs, {steps:,} steps of {BATCH}")

student, _ = load_encoder(BASE, "pytorch_model.bin")


def pooled(model, texts, max_length):
    batch = tokenizer(texts, padding=True, truncation=True, max_length=max_length,
                      return_tensors="pt").to(device)
    padding = batch["attention_mask"] == 0
    with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        hidden = model(batch["input_ids"], padding)
    return F.normalize(pool(hidden.float(), padding, "mean"), dim=-1)


def train_bi_encoder(model, scale=20.0, lr=5e-5, warmup=100):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, 1 - s / steps))
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    g = torch.Generator().manual_seed(SEED)
    order = torch.cat([torch.randperm(len(pairs), generator=g) for _ in range(EPOCHS)])
    log = []
    for step in range(steps):
        batch = [pairs[i] for i in order[step * BATCH:(step + 1) * BATCH]]
        t = pooled(model, [title for title, _ in batch], 32)
        a = pooled(model, [abstract for _, abstract in batch], 256)
        logits = scale * t @ a.T  # row i: title i against every abstract of the batch
        target = torch.arange(len(batch), device=device)
        loss = F.cross_entropy(logits, target)
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        schedule.step()
        accuracy = (logits.argmax(1) == target).float().mean().item()
        log.append((loss.item(), accuracy))
    return model.eval(), np.array(log)


start = time.time()
student, log = train_bi_encoder(student)
print(f"trained in {time.time() - start:.0f} s")

fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 3.0))
window = max(1, len(log) // 40)
smooth = np.array([log[max(0, i - window):i + 1].mean(0) for i in range(len(log))])
left.plot(smooth[:, 0], color=COLORS["enc"])
left.set_title("loss")
right.plot(smooth[:, 1], color=COLORS["att"])
right.set_title(f"title finds its abstract among {BATCH}")
for ax in (left, right):
    ax.set_xlabel("step")
plt.show()
```

<pre class="tfs-printed" markdown="0"><code>55,631 title–abstract pairs, 868 steps of 128
trained in 529 s</code></pre>

<img class="tfs-output" src="/assets/posts/arch/03/ru/output-04.png" alt="За несколько сотен шагов заголовки научились находить свои аннотации. Слева потеря падает примерно с 4,6 до 0,4, справа доля заголовков, узнавших свою аннотацию среди 128, вырастает почти с нуля до 0,9" loading="lazy">

Через несколько сотен шагов заголовок находит свою аннотацию среди 128 в девяти случаях из десяти. Но на этой задаче модель и учили. Пригодится ли умение для вопросов, которых она никогда не видела, покажет проверка.

```python
student_docs, student_scores = dense_search("MiniLM-L6, trained here", student)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MiniLM-L6, trained here</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.46</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.53</td></tr></tbody></table></div>

За десять минут модель поднялась с нуля почти до трети вопросов, хотя в обучающих данных не было ни одного. До BM25 ей всё ещё далеко, и причины просты: заголовок ещё не вопрос, да и 55 000 пар не так уж много.

Вот матрица сходства восьми статей из обучающих данных, какой она стала после обучения. Шесть заголовков из восьми нашли свою аннотацию, она стоит на диагонали. Промахи поучительны: у *SPREADING VECTORS FOR SIMILARITY SEARCH* почти нет общих слов с собственной аннотацией, а та рассказывает о квантователях, которые сжимают векторы для индекса.

И насыщенные клетки вне диагонали появились там неспроста. Две статьи о федеративном обучении, при котором данные не собирают в одном месте (строки 3 и 5), оказались близки к аннотациям друг друга, а этого от поисковика и ждут.

```python
sample = both[:8]
short = [re.sub(r"\s+", " ", titles[i])[:38] for i in sample]
with torch.no_grad():
    t = pooled(student, [titles[i] for i in sample], 32)
    a = pooled(student, [papers["abstract"][i] for i in sample], 256)
heatmap((t @ a.T).cpu().numpy(), rows=short, cols=[f"abstract {k + 1}" for k in range(8)],
        annotate=True, fmt="{:.2f}", cell=0.62, vmin=-0.2, vmax=1.0, role="enc",
        title="Titles against abstracts after training")
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.0), sharex=True)
cosine_histogram(axes[0], base_docs, base_scores, "before")
cosine_histogram(axes[1], student_docs, student_scores, "after training on our pairs")
axes[0].legend(loc="upper left", fontsize=8)
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/03/ru/output-05.png" alt="Шесть заголовков из восьми ближе всего к своей аннотации. В строках заголовки, в столбцах аннотации, и чем темнее клетка, тем больше косинус. У первого, второго, третьего, пятого, шестого и восьмого заголовка самая тёмная клетка стоит на диагонали, у четвёртого и седьмого нет" loading="lazy">

<img class="tfs-output" src="/assets/posts/arch/03/ru/output-06.png" alt="После обучения вопросы со своими статьями отделились от случайных пар. Слева, до обучения, обе группы жмутся к правому краю. Справа, после обучения, случайные пары рассыпались вокруг нуля, а вопросы со своими статьями собрались около 0,5" loading="lazy">

Конус раскрылся. Косинусы случайных пар теперь рассыпаны вокруг нуля, а у вопросов, которых модель при обучении не видела, косинус с нужной статьёй держится правее, около 0,5. Что в этом корпусе делает два текста близкими по смыслу, модель поняла из него самого.

## 5. Что можно купить за миллиард пар
{: id="5-what-a-billion-pairs-buy"}

**all-MiniLM-L6-v2** не просто самая популярная модель эмбеддингов. За месяц до того, как писался этот урок, её скачали 184 миллиона раз, больше, чем какую бы то ни было другую модель на Hugging Face Hub.

Судя по её карточке, начинали с той же самой `nreimers/MiniLM-L6-H384-uncased` и обучали её с той же функцией потерь на 1 170 060 424 парах из 290 источников. Среди них Reddit, Stack Exchange, WikiAnswers, PAQ и 41 769 185 заголовков с аннотациями из S2ORC, корпуса научных статей. Это ведь наша задача, только в 750 раз крупнее. Обучение заняло 100 000 шагов по 1024 пары на TPU v3-8.

Архитектура та же, начальные веса те же, функция потерь та же, разные только данные. Значит, сравнение с нашей моделью покажет, чего стоят данные. Веса загрузятся в наш код, а сверим мы его с `BertModel` из Hugging Face:

```python
MINILM = "sentence-transformers/all-MiniLM-L6-v2"
minilm, _ = load_encoder(MINILM)
reference = BertModel.from_pretrained(MINILM).to(device).eval()
check = tokenizer(questions[:4], padding=True, return_tensors="pt").to(device)
padding = check["attention_mask"] == 0
with torch.no_grad():
    theirs = reference(**check).last_hidden_state
    ours = minilm(check["input_ids"], padding)
gap = (ours - theirs)[~padding].abs().max().item()
print(f"largest difference from Hugging Face: {gap:.1e}")
assert gap < 1e-3
del reference

minilm_docs, minilm_scores = dense_search("all-MiniLM-L6-v2", minilm)
```

<pre class="tfs-printed" markdown="0"><code>largest difference from Hugging Face: 1.8e-06</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.53</td></tr></tbody></table></div>

Это на десять пунктов выше нашей десятиминутной модели и всё ещё на три ниже BM25. Вот и вся прибавка от того, что пар нашего рода стало в 750 раз больше, да ещё миллиард других добавился. Прежде чем идти дальше, проверим ещё кое-что, благо это ничего не стоит. Эту модель обучали с усреднением векторов, а мы возьмём у неё вектор `[CLS]`, ведь так тоже часто делают:

```python
_ = dense_search("all-MiniLM-L6-v2, [CLS] instead of the mean", minilm, "cls")
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2, [CLS] instead of the mean</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.53</td></tr></tbody></table></div>

<div class="callout callout-warn" markdown="1">
<p class="callout-label">Ловушка</p>

Двенадцати пунктов как не бывало, и ни ошибки, ни предупреждения. Векторы выглядят как векторы, поиск по-прежнему работает, только хуже. К весам модели всегда прилагается способ свести векторы токенов в один (pooling), и какой именно, написано в карточке.
</div>

Дальше самый практичный вопрос раздела. У нас есть общая модель, all-MiniLM-L6-v2, обученная на миллиарде пар, и корпус, в котором 55 000 собственных. Приспособится ли она к нему, если несколько минут дообучать её на наших заголовках и аннотациях точно так же, как мы только что учили сырую MiniLM?

```python
adapted, _ = load_encoder(MINILM)
start = time.time()
adapted, adapted_log = train_bi_encoder(adapted, lr=2e-5)
found = adapted_log[-50:, 1].mean()
print(f"adapted in {time.time() - start:.0f} s; in the last 50 steps a title found "
      f"its abstract {found:.0%} of the time")
adapted_docs, adapted_scores = dense_search("all-MiniLM-L6-v2, adapted here", adapted)
```

<pre class="tfs-printed" markdown="0"><code>adapted in 527 s; in the last 50 steps a title found its abstract 97% of the time</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2, adapted here</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.51</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.65</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.53</td></tr></tbody></table></div>

<p class="takeaway" markdown="1">Десять минут того же обучения подняли all-MiniLM-L6-v2 с 0,42 до 0,51, выше BM25.</p>

Общая модель принесла с собой то, чему миллиард пар учит о языке, а наши пары показали ей, как выглядят заголовки и аннотации этого корпуса. Более дешёвого улучшения в уроке не будет, и доступно оно каждому, у кого есть свой корпус: не нужны ни разметка, ни вопросы, хватит одной T4.

Модели **BGE** из Пекинской академии искусственного интеллекта представляют следующее поколение той же идеи <sup class="cite">[<a href="#ref-8" id="cite-8" data-ref="8" aria-label="Источник 8: Xiao, S., Liu, Z., Zhang, P., Muennighoff, N., Lian, D., &amp; Nie, J.-Y. (2023). C-Pack: packed resources for general Chinese embeddings. SIGIR 2024.">8</a>]</sup>. Архитектура снова от BERT, но предобучение нацелено на поиск, для контрастивного обучения взяли коллекцию побольше и почище, а под конец модель доучили на размеченных данных.

У модели размера base 12 слоёв шириной 768. Её карточка сообщает о двух вещах, которые легко проглядеть. Эмбеддингом служит вектор `[CLS]`, среднее тут ни при чём, а запрос, в отличие от документа, полагается начинать с инструкции. Без неё карточка обещает «небольшое ухудшение».

```python
BGE = "BAAI/bge-base-en-v1.5"
INSTRUCTION = "Represent this sentence for searching relevant passages: "
bge, _ = load_encoder(BGE)
bge_tokenizer = AutoTokenizer.from_pretrained(BGE)
bge_docs, bge_scores = dense_search("bge-base-en-v1.5", bge, "cls", INSTRUCTION,
                                   tok=bge_tokenizer)
_ = dense_search("bge-base-en-v1.5, mean pooling, no instruction", bge,
                 tok=bge_tokenizer)
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">bge-base-en-v1.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.83</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.07</td></tr></tbody></table></div>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">bge-base-en-v1.5, mean pooling, no instruction</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.51</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.66</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.07</td></tr></tbody></table></div>

У bge-base-en-v1.5 вдвое больше слоёв, и сами они вдвое шире, а результат почти такой же, как у маленькой модели, дообученной на нашем корпусе: 0,50. Индекс при этом вдвое больше, и времени на вопрос уходит втрое больше. А вторая таблица преподносит сюрприз.

Если пользоваться bge вопреки советам карточки, усреднять векторы и обойтись без инструкции, хуже она не становится. Карточка предупреждает лишь о «небольшом ухудшении» без инструкции, а здесь и оно потерялось в шуме, тогда как all-MiniLM-L6-v2 на векторах `[CLS]` потеряла двенадцать пунктов. Для одной модели способ получить общий вектор важен, для другой нет, и угадать это без проверки нельзя.

```python
table(pd.DataFrame(results))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BM25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.45</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.60</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1.03</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">34.77</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MiniLM-L6, as pre-trained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.29</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.53</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MiniLM-L6, trained here</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.46</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.53</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.53</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2, [CLS] instead of the mean</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.43</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.53</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2, adapted here</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.51</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.65</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">44.53</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">bge-base-en-v1.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.67</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.83</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.07</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">bge-base-en-v1.5, mean pooling, no instruction</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.51</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.66</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">89.07</td></tr></tbody></table></div>

## 6. Кросс-энкодер читает вопрос и статью вместе
{: id="6-the-cross-encoder-reading-the-question-and-the-paper-together"}

Би-энкодер никогда не видит запрос и документ одновременно. Он сравнивает две выжимки, сделанные независимо друг от друга.

**Кросс-энкодер** устроен как обычный BERT, который читает пару текстов в том виде, в каком она шла на вход в уроке 1. Запрос и документ составляют одну последовательность, `[CLS] query [SEP] document [SEP]`, две её части различаются номерами сегментов, и в каждом слое каждый токен запроса смотрит на каждый токен документа.

Наверху стоит классификатор, который превращает вектор `[CLS]` в одно число, оценку того, насколько документ подходит к запросу.

Такой BERT, поставленный поверх BM25, одержал в поиске одну из первых своих побед <sup class="cite">[<a href="#ref-9" id="cite-9" data-ref="9" aria-label="Источник 9: Nogueira, R., &amp; Cho, K. (2019). Passage re-ranking with BERT. arXiv:1901.04085.">9</a>]</sup>. Из трёх архитектур кросс-энкодер самый точный и самый дорогой: пока запрос не пришёл, вычислить заранее ничего нельзя.

Чтобы оценить для одного вопроса все 58 000 статей, понадобилось бы 58 000 прогонов энкодера. Поэтому кросс-энкодер работает **переранжировщиком** (reranker): быстрый поиск предлагает несколько десятков кандидатов, а он расставляет их заново.

Возьмём `cross-encoder/ms-marco-MiniLM-L6-v2`, ту же шестислойную MiniLM, но обученную на MS MARCO. В этом наборе лежат настоящие запросы к Bing, и к каждому приложены отрывки, в которых редакторы нашли ответ. Кроме энкодера, в модели есть **пулер**, доставшийся от BERT, то есть линейный слой с tanh поверх вектора `[CLS]`, и классификатор с единственным выходом.

```python
class CrossEncoder(nn.Module):
    def __init__(self, repo):
        super().__init__()
        self.encoder, extra = load_encoder(repo)
        d = self.encoder.dim
        self.pooler, self.classifier = nn.Linear(d, d), nn.Linear(d, 1)
        self.pooler.load_state_dict({"weight": extra["pooler.dense.weight"],
                                     "bias": extra["pooler.dense.bias"]})
        self.classifier.load_state_dict({"weight": extra["classifier.weight"],
                                         "bias": extra["classifier.bias"]})

    def forward(self, ids, padding, segments):
        hidden = self.encoder(ids, padding, segments)
        return self.classifier(torch.tanh(self.pooler(hidden[:, 0]))).squeeze(-1)


RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
reranker = CrossEncoder(RERANKER).to(device).eval()
reranker_tokenizer = AutoTokenizer.from_pretrained(RERANKER)
# the reference reads the PyTorch file: this model's safetensors file keeps its tensors at
# offsets that aren't multiples of four bytes; Apple's CPU math library returns NaN there
reference = AutoModelForSequenceClassification.from_pretrained(RERANKER,
                                                               use_safetensors=False)
reference = reference.to(device).eval()
pair = reranker_tokenizer([questions[0]] * 2, [texts[gold[0][0]], texts[0]], padding=True,
                          truncation=True, max_length=256, return_tensors="pt").to(device)
with torch.no_grad():
    theirs = reference(**pair).logits.squeeze(-1)
    ours = reranker(pair["input_ids"], pair["attention_mask"] == 0, pair["token_type_ids"])
print("Hugging Face:", theirs.cpu().numpy().round(3), " ours:", ours.cpu().numpy().round(3))
assert (ours - theirs).abs().max() < 1e-3
del reference
print(reranker_tokenizer.convert_ids_to_tokens(pair["input_ids"][0])[:24])
```

<pre class="tfs-printed" markdown="0"><code>Hugging Face: [ 1.074 -9.094]  ours: [ 1.074 -9.094]
[&#x27;[CLS]&#x27;, &#x27;are&#x27;, &#x27;there&#x27;, &#x27;any&#x27;, &#x27;research&#x27;, &#x27;papers&#x27;, &#x27;on&#x27;, &#x27;methods&#x27;, &#x27;to&#x27;, &#x27;com&#x27;, &#x27;##press&#x27;, &#x27;large&#x27;, &#x27;-&#x27;, &#x27;scale&#x27;, &#x27;language&#x27;, &#x27;models&#x27;, &#x27;using&#x27;, &#x27;task&#x27;, &#x27;-&#x27;, &#x27;ag&#x27;, &#x27;##nostic&#x27;, &#x27;knowledge&#x27;, &#x27;di&#x27;, &#x27;##sti&#x27;]</code></pre>

В первой паре вопрос стоит рядом со статьёй, которую он ищет, во второй тот же вопрос со случайной статьёй. Оценками здесь служат логиты, и важен только их порядок. Переранжировщик берёт 50 лучших статей, найденных на первой ступени, и ставит им собственные оценки, а всё, что стояло ниже 50-го места, ниже и остаётся.

```python
@torch.no_grad()
def rerank(name, scores, depth=50, max_length=320):
    start = time.time()
    candidates = scores.topk(depth, dim=1).indices
    reranked = torch.full_like(scores, -1e4)
    for i, question in enumerate(questions):
        docs = candidates[i].tolist()
        batch = reranker_tokenizer([question] * depth, [texts[j] for j in docs],
                                   padding=True, truncation="only_second",
                                   max_length=max_length, return_tensors="pt").to(device)
        with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            logits = reranker(batch["input_ids"], batch["attention_mask"] == 0,
                              batch["token_type_ids"])
        reranked[i, candidates[i]] = logits.float()
    seconds = time.time() - start
    display(evaluate(name, reranked, seconds, 0))
    return reranked


reranked_minilm = rerank("all-MiniLM-L6-v2 → reranker", minilm_scores.to(device))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2 → reranker</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.64</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">131.45</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr></tbody></table></div>

<p class="takeaway" markdown="1">Переранжировщик поднимает all-MiniLM-L6-v2 с 0,42 до 0,54: прочитав каждого из 50 кандидатов вместе с вопросом, он ставит нужную статью в первую пятёрку ещё примерно для 70 вопросов.</p>

Зато на вопрос у него уходит 131 мс, в пятьсот раз больше, чем у поиска, который нашёл кандидатов. Такую сделку переранжировщик предлагает всегда.

## 7. ColBERT хранит вектор для каждого токена
{: id="7-colbert-a-vector-for-every-token"}

Между двумя крайностями стоит **позднее взаимодействие** (late interaction), которое придумали в Стэнфорде Омар Хаттаб и Матей Захария <sup class="cite">[<a href="#ref-10" id="cite-10" data-ref="10" aria-label="Источник 10: Khattab, O., &amp; Zaharia, M. (2020). ColBERT: efficient and effective passage search via contextualized late interaction over BERT. SIGIR 2020.">10</a>]</sup>. Как и би-энкодер, ColBERT кодирует запрос и документ порознь, поэтому документы можно проиндексировать заранее.

Но, в отличие от би-энкодера, ColBERT хранит вектор для каждого токена. Линейный слой сжимает такой вектор с 768 чисел до 128, и его приводят к единичной длине.

Встречаются запрос и документ только в самом конце, в операции **MaxSim**: каждый токен запроса находит самый похожий на него токен документа, а сумма этих лучших совпадений и становится оценкой документа. Рядом с переранжировщиком на основе BERT поиск, по словам авторов, вышел «на два порядка быстрее» и потребовал «на четыре порядка меньше операций (FLOPs) на запрос».

$$\text{score}(q, d) = \sum_{i \in q} \max_{j \in d} \cos(q_i, d_j)$$

<img class="tfs-figure tfs-light" src="/assets/posts/arch/03/ru/maxsim-light.png" width="760" alt="MaxSim находит каждому токену запроса самый похожий токен документа. Оценкой документа служит сумма этих максимумов. Здесь rotary выбирает rotation, position находит position, а токены [MASK], которыми дополнен запрос, тоже ищут себе пару" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/03/ru/maxsim-dark.png" width="760" alt="MaxSim находит каждому токену запроса самый похожий токен документа. Оценкой документа служит сумма этих максимумов. Здесь rotary выбирает rotation, position находит position, а токены [MASK], которыми дополнен запрос, тоже ищут себе пару" loading="lazy">

Чтобы загрузить настоящую модель, ColBERTv2 <sup class="cite">[<a href="#ref-11" id="cite-11" data-ref="11" aria-label="Источник 11: Santhanam, K., Khattab, O., Saad-Falcon, J., Potts, C., &amp; Zaharia, M. (2022). ColBERTv2: effective and efficient retrieval via lightweight late interaction. NAACL 2022.">11</a>]</sup>, надо знать несколько мелочей. Энкодером в ней служит BERT-base. Запрос после `[CLS]` открывается одним токеном-меткой, документ другим, и код ColBERT записывает их в свободные ячейки словаря BERT, `[unused0]` и `[unused1]`.

Запрос всегда занимает ровно 32 токена. Место, которое осталось после вопроса, заполняют токены `[MASK]`. Внимание модели их пропускает, но их выходные векторы всё равно участвуют в MaxSim.

В статье это названо **обогащением запроса** (query augmentation): маски превращаются в дополнительные размытые слова запроса, и модель вкладывает в них то, что вопрос подразумевал. Токены документа, которые состоят из знаков препинания, в индекс не попадают.

```python
class ColBERT(nn.Module):
    def __init__(self, repo):
        super().__init__()
        self.encoder, extra = load_encoder(repo)
        self.linear = nn.Linear(self.encoder.dim, 128, bias=False)
        self.linear.load_state_dict({"weight": extra["linear.weight"]})

    def forward(self, ids, padding):
        return F.normalize(self.linear(self.encoder(ids, padding)), dim=-1)


COLBERT = "colbert-ir/colbertv2.0"
colbert = ColBERT(COLBERT).to(device).eval()
colbert_tokenizer = AutoTokenizer.from_pretrained(COLBERT)
Q_MARKER, D_MARKER = colbert_tokenizer.convert_tokens_to_ids(["[unused0]", "[unused1]"])
punctuation = colbert_tokenizer.convert_tokens_to_ids(list(string.punctuation))
PUNCTUATION = torch.tensor(punctuation, device=device)

reference = BertModel.from_pretrained(COLBERT).to(device).eval()
check = colbert_tokenizer(questions[:4], padding=True, return_tensors="pt").to(device)
padding = check["attention_mask"] == 0
with torch.no_grad():
    theirs = reference(**check).last_hidden_state
    ours = colbert.encoder(check["input_ids"], padding)
gap = (ours - theirs)[~padding].abs().max().item()
print(f"ColBERTv2's encoder, largest difference from Hugging Face: {gap:.1e}")
assert gap < 1e-3
del reference


@torch.no_grad()
def colbert_queries(texts, length=32):
    batch = colbert_tokenizer([". " + t for t in texts], padding="max_length",
                              truncation=True, max_length=length,
                              return_tensors="pt").to(device)
    ids, attended = batch["input_ids"], batch["attention_mask"]
    ids[:, 1] = Q_MARKER  # the original ColBERT code's trick: ". " held the marker's place
    ids[ids == colbert_tokenizer.pad_token_id] = colbert_tokenizer.mask_token_id
    with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        return colbert(ids, attended == 0).to(half), ids


@torch.no_grad()
def colbert_documents(texts, length=180):
    batch = colbert_tokenizer([". " + t for t in texts], padding=True, truncation=True,
                              max_length=length, return_tensors="pt").to(device)
    ids, attended = batch["input_ids"], batch["attention_mask"]
    ids[:, 1] = D_MARKER
    with torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
        vectors = colbert(ids, attended == 0)
    keep = (attended == 1) & ~torch.isin(ids, PUNCTUATION)
    return (vectors * keep.unsqueeze(-1)).to(half), keep, ids
```

<pre class="tfs-printed" markdown="0"><code>ColBERTv2&#x27;s encoder, largest difference from Hugging Face: 2.1e-06</code></pre>

Прежде чем что-либо индексировать, посмотрим на MaxSim в деле, на первом вопросе и статье, которую он ищет. В строках стоят токены вопроса, в столбцах первые токены статьи, то есть заголовок и начало аннотации. Самая тёмная клетка строки и есть то совпадение, которое эта строка добавляет в сумму.

```python
q_vectors, q_ids = colbert_queries(questions[:1])
d_vectors, d_keep, d_ids = colbert_documents([texts[gold[0][0]]])
q_tokens = colbert_tokenizer.convert_ids_to_tokens(q_ids[0])
d_tokens = colbert_tokenizer.convert_ids_to_tokens(d_ids[0])
shown = [j for j in range(len(d_tokens)) if d_keep[0, j]][:36]
n_words = q_tokens.index("[SEP]") + 1
similarity = (q_vectors[0, :n_words].float() @ d_vectors[0, shown].float().T).cpu().numpy()
heatmap(similarity, rows=q_tokens[:n_words], cols=[d_tokens[j] for j in shown], cell=0.26,
        vmin=0.0, vmax=1.0, title="MaxSim: the question against the paper's first tokens")
plt.show()
print("best match of each question token:")
print(", ".join(f"{q}→{d_tokens[shown[j]]}" for q, j in zip(q_tokens[2:n_words - 1],
                                                          similarity.argmax(1)[2:-1])))
```

<img class="tfs-output" src="/assets/posts/arch/03/ru/output-07.png" alt="Самые тёмные клетки достались одинаковым токенам вопроса и статьи. Токены language, models, di и ##sti находят в статье самих себя, ##llation находит ##lling, а large по смыслу выбирает tiny" loading="lazy">

<pre class="tfs-printed" markdown="0"><code>best match of each question token:
are→the, there→are, any→the, research→natural, papers→[unused1], on→of, methods→of, to→of, com→pre, ##press→##sti, large→tiny, -→of, scale→models, language→language, models→models, using→of, task→tasks, -→[CLS], ag→natural, ##nostic→bert, knowledge→understanding, di→di, ##sti→##sti, ##llation→##lling, techniques→of, ?→models</code></pre>

Самые сильные совпадения вышли у двойников, кусочек за кусочком: *di*, *##sti* и *##llation* находят *di*, *##sti* и *##lling* из *TinyBERT: Distilling BERT*, а *language* и *models* находят самих себя.

Бывают совпадения и по смыслу, при разном написании: *large* («большой») находит *tiny* («крошечный»). Служебные слова вопроса, *are*, *there*, *on* и *to*, довольствуются ближайшим служебным словом. К оценке каждой статьи они прибавляют понемногу и ничего не решают.

Теперь возьмёмся за весь корпус. Для каждой статьи индекс хранит до 180 векторов по 128 чисел. На видеокарте можно позволить себе полный перебор и для каждого вопроса посчитать MaxSim со всеми статьями, блок за блоком.

```python
start = time.time()
order = np.argsort([-len(t) for t in texts])
index = torch.zeros(len(texts), 180, 128, dtype=half, device=device)
n_vectors = 0
for s in range(0, len(texts), 128):
    rows = order[s:s + 128]
    vectors, keep, _ = colbert_documents([texts[i] for i in rows])
    index[torch.as_tensor(rows, device=device), :vectors.shape[1]] = vectors
    n_vectors += keep.sum().item()
print(f"indexed in {time.time() - start:.0f} s: {n_vectors:,} vectors, "
      f"{n_vectors / len(texts):.0f} per paper")


@torch.no_grad()
def maxsim_search(query_vectors, block=2048):
    scores = torch.empty(len(query_vectors), len(index), device=device)
    for qs in range(0, len(query_vectors), 16):
        q = query_vectors[qs:qs + 16]
        for ds in range(0, len(index), block):
            sim = torch.einsum("aqd,nld->anql", q, index[ds:ds + block])
            scores[qs:qs + 16, ds:ds + block] = sim.amax(-1).float().sum(-1)
    return scores


start = time.time()
colbert_scores = maxsim_search(colbert_queries(questions)[0])
if device == "cuda":
    torch.cuda.synchronize()
evaluate("ColBERTv2", colbert_scores, time.time() - start, n_vectors * 128 * 2)
```

<pre class="tfs-printed" markdown="0"><code>indexed in 209 s: 7,982,607 vectors, 138 per paper</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ColBERTv2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.47</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.62</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">13.77</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2,043.55</td></tr></tbody></table></div>

Среди моделей, которые сжимают текст в один вектор, ColBERTv2 занял бы место посередине. Он набрал 0,47, больше BM25 и all-MiniLM-L6-v2, но меньше bge и дообученной MiniLM. Платить приходится индексом: восемь миллионов векторов в float16 занимают 2 ГБ, в двадцать с лишним раз больше, чем у bge, а на вопрос даже на видеокарте уходит 14 мс.

Как и переранжировщик, он узнал, какой документ считать подходящим, из веб-запросов MS MARCO, и вопросов о научных статьях ему при этом не показывали.

## 8. Собираем поисковик
{: id="8-a-search-engine"}

Каждый способ смотрел на вопросы по-своему, и ошибаются они в разных местах. BM25 неоткуда знать, что *сжатие модели* и *дистилляция* связаны, а эмбеддинг может не заметить, что вопрос называет конкретный датасет.

Проще всего соединить рейтинги **слиянием по обратным рангам** (reciprocal rank fusion) <sup class="cite">[<a href="#ref-12" id="cite-12" data-ref="12" aria-label="Источник 12: Cormack, G. V., Clarke, C. L. A., &amp; Büttcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. SIGIR 2009.">12</a>]</sup>. Каждая статья получает $$\sum_r 1 / (60 + \text{ранг}_r)$$, где сумма берётся по всем рейтингам $$r$$, в которые она попала. Обучать здесь нечего, и калибровать оценки не нужно, в этом и прелесть. Баллы BM25 и косинусы измеряются в шкалах, у которых нет ничего общего, а места в рейтинге сопоставимы сами собой.

<img class="tfs-figure tfs-light" src="/assets/posts/arch/03/ru/pipeline-light.png" width="760" alt="Поисковик идёт от дешёвых ступеней к дорогой. BM25 ищет среди всех статей по словам, би-энкодер по смыслу, и каждый отдаёт первую сотню. Слияние по обратным рангам соединяет два рейтинга, а кросс-энкодер читает запрос вместе с каждым из 50 лучших кандидатов, после чего остаются пять статей" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/03/ru/pipeline-dark.png" width="760" alt="Поисковик идёт от дешёвых ступеней к дорогой. BM25 ищет среди всех статей по словам, би-энкодер по смыслу, и каждый отдаёт первую сотню. Слияние по обратным рангам соединяет два рейтинга, а кросс-энкодер читает запрос вместе с каждым из 50 лучших кандидатов, после чего остаются пять статей" loading="lazy">

```python
def fuse(*rankings, k=60, depth=100):
    fused = torch.zeros_like(rankings[0])
    weight = 1 / (k + torch.arange(1, depth + 1, device=fused.device, dtype=fused.dtype))
    for scores in rankings:
        top = scores.topk(depth, dim=1).indices
        fused.scatter_add_(1, top, weight.expand_as(top).contiguous())
    return fused


bm25_gpu = bm25_scores.to(device)
for name, scores in [("MiniLM-L6, trained here", student_scores),
                     ("all-MiniLM-L6-v2", minilm_scores),
                     ("all-MiniLM-L6-v2, adapted here", adapted_scores),
                     ("bge-base-en-v1.5", bge_scores)]:
    evaluate(f"BM25 + {name}", fuse(bm25_gpu, scores), 0, 0)
hybrid = fuse(bm25_gpu, adapted_scores)
reranked = rerank("BM25 + MiniLM adapted → reranker", hybrid)
engine_scores = fuse(hybrid, reranked, depth=50)  # the reranker's order and the hybrid's
evaluate("BM25 + MiniLM adapted + reranker, fused", engine_scores, 0, 0)
table(pd.DataFrame(results).drop(columns=["ms per question", "index, MB"]))
```

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">ms per question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">index, MB</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BM25 + MiniLM adapted → reranker</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">132.62</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr></tbody></table></div>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">method</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@5</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">recall@20</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BM25</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.45</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.60</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MiniLM-L6, as pre-trained</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.00</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">MiniLM-L6, trained here</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.32</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.46</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.42</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.59</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2, [CLS] instead of the mean</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.30</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.43</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2, adapted here</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.51</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.65</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">bge-base-en-v1.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.50</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.67</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">bge-base-en-v1.5, mean pooling, no instruction</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.51</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.66</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">all-MiniLM-L6-v2 → reranker</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.54</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.64</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">ColBERTv2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.47</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.62</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BM25 + MiniLM-L6, trained here</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.47</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.63</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BM25 + all-MiniLM-L6-v2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.53</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.68</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BM25 + all-MiniLM-L6-v2, adapted here</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.56</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.70</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BM25 + bge-base-en-v1.5</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.69</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BM25 + MiniLM adapted → reranker</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.55</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.71</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">BM25 + MiniLM adapted + reranker, fused</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">0.73</td></tr></tbody></table></div>

Слияние оказалось самой выгодной покупкой в таблице. BM25 + all-MiniLM-L6-v2 даёт 0,53, на одиннадцать пунктов больше, чем модель в одиночку, и на восемь больше, чем BM25, потому что каждый из двух рейтингов находит то, что упустил другой. Даже наша десятиминутная модель, у которой самой по себе 0,32, прибавляет BM25 два пункта.

С дообученной MiniLM гибрид доходит до 0,56, не хуже, чем bge вместе с BM25. Переранжировщик поверх такого гибрида в первой пятёрке ничего не меняет: кандидаты уже настолько хороши, что его суждение, воспитанное на запросах к Bing, не лучше суждения самого гибрида.

<p class="takeaway" markdown="1">Зато если слить порядок переранжировщика с порядком гибрида, два суждения вместе дают лучший результат урока, 0,59 в первой пятёрке и 0,73 в первой двадцатке.</p>

Своего индекса ни слияние, ни переранжировщик не заводят, поэтому обходятся они ровно во столько, во сколько обходятся их части. Вот вся картина целиком, качество рядом со временем на вопрос и с памятью под индекс:

```python
frame = pd.DataFrame(results).set_index("method")
single = ["BM25", "MiniLM-L6, trained here", "all-MiniLM-L6-v2",
          "all-MiniLM-L6-v2, adapted here", "bge-base-en-v1.5", "ColBERTv2"]
points = {name: frame.loc[name] for name in single}
parts = frame.loc[["BM25", "all-MiniLM-L6-v2, adapted here",
                   "BM25 + MiniLM adapted → reranker"]].sum()
engine = "BM25 + MiniLM adapted + reranker, fused"
points["the search engine"] = pd.Series({"recall@5": frame.loc[engine, "recall@5"],
                                         "ms per question": parts["ms per question"],
                                         "index, MB": parts["index, MB"]})

fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.8), sharey=True)
for name, row in points.items():
    special = {"BM25": COLORS["data"], "the search engine": COLORS["att"]}
    color = special.get(name, COLORS["enc"])
    for ax, x in ((left, row["ms per question"]), (right, row["index, MB"])):
        ax.scatter(x, row["recall@5"], s=55, color=color, zorder=3)
        left_side = name in ("all-MiniLM-L6-v2, adapted here", "BM25")
        ax.annotate(name, (x, row["recall@5"]), xytext=(-6 if left_side else 6, 4),
                    textcoords="offset points", fontsize=8,
                    ha="right" if left_side else "left")
for ax in (left, right):
    ax.set_xscale("log")
    ax.margins(x=0.3)
left.set_xlabel("milliseconds per question, log scale")
right.set_xlabel("index size, MB, log scale")
left.set_ylabel("recall@5")
left.set_title("Quality against time")
right.set_title("Quality against memory")
plt.show()
```

<img class="tfs-output" src="/assets/posts/arch/03/ru/output-08.png" alt="Собранный поисковик точнее всех, но и медленнее всех. По вертикали recall@5, по горизонтали слева миллисекунды на вопрос, справа размер индекса в мегабайтах, обе шкалы логарифмические. У поисковика 0,59 и больше 100 мс на вопрос, дообученная all-MiniLM-L6-v2 и bge-base-en-v1.5 держатся около 0,5, а больше всего памяти, около 2000 МБ, требует ColBERTv2" loading="lazy">

На обоих графиках поисковик стоит наверху в одиночестве. Почти всё его время уходит на переранжировщик, около 130 мс на вопрос на T4. Остальные отвечают примерно за миллисекунду или быстрее, кроме ColBERT, которому вдобавок нужно в двадцать раз больше памяти, чем кому бы то ни было ещё.

Места, где способы расходятся, поучительнее средних чисел. Для каждого вопроса найдём, на каком месте стоит первая верная статья у BM25 и у дообученной MiniLM, и посмотрим на вопросы, где один из способов находит статью сразу, а другой прячет её глубоко внизу.

```python
def first_rank(scores):
    order = scores.argsort(dim=1, descending=True).cpu().numpy()
    position = np.empty_like(order)
    position[np.arange(len(order))[:, None], order] = np.arange(order.shape[1])
    return np.array([min(position[i, g]) + 1 for i, g in enumerate(gold)])


ranks = pd.DataFrame({"question": questions, "BM25": first_rank(bm25_gpu),
                      "MiniLM": first_rank(adapted_scores),
                      "engine": first_rank(engine_scores)})
words_win = ranks[(ranks["BM25"] <= 3) & (ranks["MiniLM"] > 50)]
meaning_wins = ranks[(ranks["MiniLM"] <= 3) & (ranks["BM25"] > 50)]
print(f"BM25 in the top 3, MiniLM below 50: {len(words_win)} questions; "
      f"the other way round: {len(meaning_wins)}")
display(table(pd.concat([words_win.head(3), meaning_wins.head(3)])))
```

<pre class="tfs-printed" markdown="0"><code>BM25 in the top 3, MiniLM below 50: 13 questions; the other way round: 22</code></pre>

<div class="tfs-table-wrap"><table class="tfs-table" style="border-collapse:collapse;font-family:'IBM Plex Sans', -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;font-size:13.5px;line-height:1.45;margin:4px 0 8px;"><thead><tr><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:left;">question</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">BM25</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">MiniLM</th><th style="padding:7px 14px;border-bottom:2px solid #B9C0CB;font-weight:600;color:#5B6575;font-size:12px;letter-spacing:0.02em;text-align:right;">engine</th></tr></thead><tbody><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">In the context of natural language processing, I am looking for research that explores the relationship between a model&#x27;s prediction entropy and its tendencies to copy existing text versus generating novel content. Can you recommend a paper?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">162</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">How to achieve zero-shot lip reading?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">187</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Is there any work that allows large numbers of model outputs to be encoded and compared by causal language models in a single forward pass?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">846</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Can you recommend a conversational QA dataset where the human questioner does not have access to the evidence passage to simulate a more real-world information-seeking environment?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">155</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">2</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">23</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">Can you suggest any literature that explores the idea of training neural networks to translate text passages into related questions?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">100</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">1</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">4</td></tr><tr><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:left;max-width:460px;white-space:normal;">When using pretrained transformer models for generating sentence embeddings, I&#x27;ve heard different strategies such as mean pooling and using the CLS token&#x27;s embedding. What study shows that mean pooling outperforms CLS in semantic similarity tasks?</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">59</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">3</td><td style="padding:7px 14px;border-bottom:1px solid #E6E9EE;vertical-align:top;text-align:right;font-variant-numeric:tabular-nums;max-width:460px;white-space:normal;">16</td></tr></tbody></table></div>

BM25 побеждает, когда вопрос держится на редком точном выражении: *zero-shot lip reading* (чтение по губам без единого обучающего примера), *prediction entropy* (энтропия предсказаний), *a single forward pass* (один прямой проход). Дообученная модель берёт своё на пересказе. Вопрос о сетях, которые учатся «превращать отрывки текста в вопросы по ним», ищет статью *Learning to Ask: Neural Question Generation for Reading Comprehension*, а слов из её заголовка в нём почти нет.

Слияние сохраняет большую часть того, что нашли оба, хотя и не всё. Статья о наборе данных QuAC, которую MiniLM поставила второй, в поисковике съехала на 23-е место, потому что BM25 отвёл ей 155-е.

Последний вопрос в таблице касается самого этого урока. В нём спрашивают, какая работа показала, что при сравнении предложений по смыслу усреднение лучше `[CLS]`, и нужна ему статья о Sentence-BERT. У BM25 она на 59-м месте, у дообученной MiniLM на 3-м.

## 9. Ваш собственный поисковик
{: id="9-your-own-search-engine"}

Всё готово для практического итога урока, функции, которая принимает вопрос обычными словами и возвращает статьи. Спросим её о работах, на которых построен этот курс.

```python
@torch.no_grad()
def search(question, k=5, depth=50):
    words_ranked = torch.from_numpy(bm25.scores(question)).to(device)[None]
    meaning = embed(adapted, [question], 64) @ adapted_docs.T
    candidates = fuse(words_ranked, meaning).topk(depth, dim=1).indices[0].tolist()
    batch = reranker_tokenizer([question] * depth, [texts[j] for j in candidates],
                               padding=True, truncation="only_second", max_length=320,
                               return_tensors="pt").to(device)
    padding = batch["attention_mask"] == 0
    logits = reranker(batch["input_ids"], padding, batch["token_type_ids"])
    # fuse the two orders, as above: the candidates' own and the reranker's
    by_reranker = logits.argsort(descending=True).argsort()
    by_hybrid = torch.arange(depth, device=device)
    score = 1 / (61 + by_hybrid) + 1 / (61 + by_reranker)
    best = score.topk(k).indices.tolist()
    return [re.sub(r"\s+", " ", titles[candidates[j]])[:110] for j in best]


for question in [
    "a pre-training task where a discriminator spots tokens replaced by a small generator",
    "attention that keeps separate vectors for a token's content and its relative position",
    "do contextual word vectors of BERT occupy a narrow cone of the space?",
    "fast sentence similarity search with siamese BERT networks",
    "late interaction retrieval with compressed token vectors",
]:
    print(question)
    for rank, title in enumerate(search(question), 1):
        print(f"   {rank}. {title}")
```

<pre class="tfs-printed" markdown="0"><code>a pre-training task where a discriminator spots tokens replaced by a small generator
   1. ELECTRA: PRE-TRAINING TEXT ENCODERS AS DISCRIMINATORS RATHER THAN GENERATORS
   2. Learning to Sample Replacements for ELECTRA Pre-Training
   3. ELECTRA: PRE-TRAINING TEXT ENCODERS AS DISCRIMINATORS RATHER THAN GENERATORS
   4. Training ELECTRA Augmented with Multi-word Selection
   5. Published as a conference paper at ICLR 2022 PRETRAINING TEXT ENCODERS WITH ADVERSARIAL MIXTURE OF TRAINING SI
attention that keeps separate vectors for a token&#x27;s content and its relative position
   1. Self-Attention with Relative Position Representations
   2. PermuteFormer: Efficient Relative Position Encoding for Long Sequences
   3. A Simple and Effective Positional Encoding for Transformers
   4. Published as a conference paper at ICLR 2017 FRUSTRATINGLY SHORT ATTENTION SPANS IN NEURAL LANGUAGE MODELING
   5. A Target Attention Model for Neural Machine Translation
do contextual word vectors of BERT occupy a narrow cone of the space?
   1. How does BERT capture semantics? A closer look at polysemous words
   2. Unsupervised Contextualized Document Representation
   3. Open Sesame: Getting Inside BERT&#x27;s Linguistic Knowledge
   4. Sentence Selection Strategies for Distilling Word Embeddings from BERT
   5. OoMMix: Out-of-manifold Regularization in Contextual Embedding Space for Text Classification
fast sentence similarity search with siamese BERT networks
   1. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks
   2. Structure-aware Sentence Encoder in BERT-Based Siamese Network
   3. Efficient Nearest Neighbor Emotion Classification with BERT-whitening
   4. Semantic Textual Similarity with Siamese Neural Networks
   5. An Unsupervised Sentence Embedding Method by Mutual Information Maximization
late interaction retrieval with compressed token vectors
   1. ColBERTv2: Effective and Efficient Retrieval via Lightweight Late Interaction
   2. CITADEL: Conditional Token Interaction via Dynamic Lexical Routing for Efficient and Effective Multi-Vector Re
   3. LI-RAGE: Late Interaction Retrieval Augmented Generation with Explicit Signals for Open-Domain Table Question 
   4. SDR: Efficient Neural Re-ranking using Succinct Document Representation
   5. Inflate and Shrink: Enriching and Reducing Interactions for Fast Text-Image Retrieval</code></pre>

В трёх случаях из пяти нужная статья стоит первой. ELECTRA попала в список дважды, потому что и в корпусе она лежит дважды. Те же эмбеддинги выловили бы этот дубликат, если бы мы прошлись по корпусу в поисках повторов.

На вопрос о DeBERTa поисковик отвечает более ранней работой Шоу с соавторами об относительных позициях и другими способами кодировать позиции, но самой DeBERTa среди ответов нет. Вопрос об узком конусе промахнулся мимо той самой статьи, где этот конус нашли, хотя в корпусе она есть. Поисковик предпочёл работы о семантике BERT, в которых больше слов из вопроса.

## 10. Что выбрать сегодня
{: id="10-which-one-to-use-today"}

Таблица этого урока в миниатюре повторяет то, что раз за разом показывают большие тесты поиска. BM25 упрямо не даёт обойти себя намного, и выбрасывать его не стоит никогда: он находит имена, числа, коды и редкие термины, которые в эмбеддинге расплываются и сливаются с соседними.

Би-энкодер ловит пересказ и смысл, а обходится в один вектор на документ. Соединить его с BM25 почти ничего не стоит, и обычно вместе они лучше, чем порознь.

Кросс-энкодер, прочитав несколько десятков лучших кандидатов, прибавляет ещё качества, а расплачиваться за это приходится задержкой на каждом запросе. У нас он поднял слабый поиск на двенадцать пунктов, а сильный гибрид лишь тогда, когда его порядок слили с порядком самого гибрида.

ColBERT приносит сравнение по токенам уже на первую ступень и расплачивается памятью. Сжатие остатков (residual compression) в ColBERTv2 уменьшает этот индекс «в 6–10 раз», а движок PLAID ищет по нему быстрее обычного ColBERTv2, самое большее «в 7 раз на GPU и в 45 раз на CPU» <sup class="cite">[<a href="#ref-13" id="cite-13" data-ref="13" aria-label="Источник 13: Santhanam, K., Khattab, O., Potts, C., &amp; Zaharia, M. (2022). PLAID: an efficient engine for late interaction retrieval. CIKM 2022.">13</a>]</sup>.

Выбирать модель эмбеддингов теперь начинают с таблицы лидеров вроде MTEB <sup class="cite">[<a href="#ref-14" id="cite-14" data-ref="14" aria-label="Источник 14: Muennighoff, N., Tazi, N., Magne, L., &amp; Reimers, N. (2022). MTEB: massive text embedding benchmark. EACL 2023.">14</a>]</sup>, а потом проверяют выбор на собственных данных, потому что задачи в таблице чужие.

С 2024 года верхние места в ней занимают по большей части уже декодеры, большие языковые модели вроде NV-Embed и Qwen3-Embedding, которые тот же контрастивный рецепт превратил в модели эмбеддингов.

И на самом LitSearch лучшей моделью эмбеддингов в статье оказалась одна из них, GritLM на 7 миллиардов параметров, с recall@5 в 74,8 % на узких вопросах. О декодерах и пойдёт речь в следующих уроках.

Два вывода урока стоит унести в собственные проекты. Первый из них о данных, которые уже есть у вас под рукой: десять минут обучения на заголовках и аннотациях самого корпуса, без разметки и без единого запроса, прибавили общей модели девять пунктов. Если ваши документы устроены похоже, воспользуйтесь этим прежде, чем покупать модель побольше.

Второй о карточке: она такая же часть модели, как и веса. Стоило взять у тех же весов не тот вектор, и двенадцать пунктов пропали без единого слова предупреждения.

Вот паспорт Sentence-BERT и семейное древо с ветвью этого урока:

<img class="tfs-figure tfs-light" src="/assets/posts/arch/03/ru/passport-light.png" width="760" alt="Паспорт Sentence-BERT умещается на такой же карточке. Опубликован в августе 2019 года, Раймерс и Гуревич, Дармштадтский технический университет. Би-энкодер: один энкодер применяют к каждому тексту отдельно. В основе BERT или RoBERTa. На выходе один вектор на текст, среднее векторов его токенов, сравнивают их по косинусу. В 2019 году обучался примерно на миллионе пар предложений из SNLI и MultiNLI, сегодня такие модели обучают контрастивно, с отрицательными примерами из батча, и пар бывает до миллиарда. Родственники: кросс-энкодер и ColBERT. Хорош для поиска по смыслу, подбора документов в RAG, кластеризации и поиска дубликатов, не годится для точных имён и чисел" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/03/ru/passport-dark.png" width="760" alt="Паспорт Sentence-BERT умещается на такой же карточке. Опубликован в августе 2019 года, Раймерс и Гуревич, Дармштадтский технический университет. Би-энкодер: один энкодер применяют к каждому тексту отдельно. В основе BERT или RoBERTa. На выходе один вектор на текст, среднее векторов его токенов, сравнивают их по косинусу. В 2019 году обучался примерно на миллионе пар предложений из SNLI и MultiNLI, сегодня такие модели обучают контрастивно, с отрицательными примерами из батча, и пар бывает до миллиарда. Родственники: кросс-энкодер и ColBERT. Хорош для поиска по смыслу, подбора документов в RAG, кластеризации и поиска дубликатов, не годится для точных имён и чисел" loading="lazy">

<img class="tfs-figure tfs-light" src="/assets/posts/arch/03/ru/family-light.png" width="760" alt="На семейном древе выделена ветвь эмбеддингов и поиска. Два первых урока, BERT и путь от RoBERTa до ModernBERT, уже пройдены, впереди декодеры, энкодер вместе с декодером и модели не только для текста" loading="lazy">
<img class="tfs-figure tfs-dark" src="/assets/posts/arch/03/ru/family-dark.png" width="760" alt="На семейном древе выделена ветвь эмбеддингов и поиска. Два первых урока, BERT и путь от RoBERTa до ModernBERT, уже пройдены, впереди декодеры, энкодер вместе с декодером и модели не только для текста" loading="lazy">

## Источники
{: id="references"}

1. {:#ref-1} Reimers, N., & Gurevych, I. (2019). [Sentence-BERT: sentence embeddings using Siamese BERT-networks](https://arxiv.org/abs/1908.10084). *EMNLP-IJCNLP 2019*. <a class="ref-back" href="#cite-1" aria-label="Вернуться к тексту">&#8617;</a>
2. {:#ref-2} Ajith, A., Xia, M., Chevalier, A., Goyal, T., Chen, D., & Gao, T. (2024). [LitSearch: a retrieval benchmark for scientific literature search](https://arxiv.org/abs/2407.18940). *EMNLP 2024*. <a class="ref-back" href="#cite-2" aria-label="Вернуться к тексту">&#8617;</a>
3. {:#ref-3} Robertson, S. E., Walker, S., Jones, S., Hancock-Beaulieu, M., & Gatford, M. (1995). [Okapi at TREC-3](https://trec.nist.gov/pubs/trec3/papers/city.ps.gz). *The Third Text REtrieval Conference (TREC-3)*, NIST SP 500-226. <a class="ref-back" href="#cite-3" aria-label="Вернуться к тексту">&#8617;</a>
4. {:#ref-4} Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., & Zhou, M. (2020). [MiniLM: deep self-attention distillation for task-agnostic compression of pre-trained transformers](https://arxiv.org/abs/2002.10957). *NeurIPS 2020*. <a class="ref-back" href="#cite-4" aria-label="Вернуться к тексту">&#8617;</a>
5. {:#ref-5} Henderson, M., Al-Rfou, R., Strope, B., Sung, Y., Lukács, L., Guo, R., Kumar, S., Miklos, B., & Kurzweil, R. (2017). [Efficient natural language response suggestion for Smart Reply](https://arxiv.org/abs/1705.00652). arXiv:1705.00652. <a class="ref-back" href="#cite-5" aria-label="Вернуться к тексту">&#8617;</a>
6. {:#ref-6} Karpukhin, V., Oğuz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., & Yih, W. (2020). [Dense passage retrieval for open-domain question answering](https://arxiv.org/abs/2004.04906). *EMNLP 2020*. <a class="ref-back" href="#cite-6" aria-label="Вернуться к тексту">&#8617;</a>
7. {:#ref-7} van den Oord, A., Li, Y., & Vinyals, O. (2018). [Representation learning with contrastive predictive coding](https://arxiv.org/abs/1807.03748). arXiv:1807.03748. <a class="ref-back" href="#cite-7" aria-label="Вернуться к тексту">&#8617;</a>
8. {:#ref-8} Xiao, S., Liu, Z., Zhang, P., Muennighoff, N., Lian, D., & Nie, J.-Y. (2023). [C-Pack: packed resources for general Chinese embeddings](https://arxiv.org/abs/2309.07597). *SIGIR 2024*. <a class="ref-back" href="#cite-8" aria-label="Вернуться к тексту">&#8617;</a>
9. {:#ref-9} Nogueira, R., & Cho, K. (2019). [Passage re-ranking with BERT](https://arxiv.org/abs/1901.04085). arXiv:1901.04085. <a class="ref-back" href="#cite-9" aria-label="Вернуться к тексту">&#8617;</a>
10. {:#ref-10} Khattab, O., & Zaharia, M. (2020). [ColBERT: efficient and effective passage search via contextualized late interaction over BERT](https://arxiv.org/abs/2004.12832). *SIGIR 2020*. <a class="ref-back" href="#cite-10" aria-label="Вернуться к тексту">&#8617;</a>
11. {:#ref-11} Santhanam, K., Khattab, O., Saad-Falcon, J., Potts, C., & Zaharia, M. (2022). [ColBERTv2: effective and efficient retrieval via lightweight late interaction](https://arxiv.org/abs/2112.01488). *NAACL 2022*. <a class="ref-back" href="#cite-11" aria-label="Вернуться к тексту">&#8617;</a>
12. {:#ref-12} Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). [Reciprocal rank fusion outperforms Condorcet and individual rank learning methods](https://doi.org/10.1145/1571941.1572114). *SIGIR 2009*. <a class="ref-back" href="#cite-12" aria-label="Вернуться к тексту">&#8617;</a>
13. {:#ref-13} Santhanam, K., Khattab, O., Potts, C., & Zaharia, M. (2022). [PLAID: an efficient engine for late interaction retrieval](https://arxiv.org/abs/2205.09707). *CIKM 2022*. <a class="ref-back" href="#cite-13" aria-label="Вернуться к тексту">&#8617;</a>
14. {:#ref-14} Muennighoff, N., Tazi, N., Magne, L., & Reimers, N. (2022). [MTEB: massive text embedding benchmark](https://arxiv.org/abs/2210.07316). *EACL 2023*. <a class="ref-back" href="#cite-14" aria-label="Вернуться к тексту">&#8617;</a>
15. {:#ref-15} Ethayarajh, K. (2019). [How contextual are contextualized word representations? Comparing the geometry of BERT, ELMo, and GPT-2 embeddings](https://arxiv.org/abs/1909.00512). *EMNLP-IJCNLP 2019*.
{: .tfs-refs}

<p class="tfs-neighbours"><a href="/blog/2026/transformer-architectures-02-modernbert/">← Урок 2. Как менялся BERT от RoBERTa до ModernBERT</a> <a href="/blog/2026/transformer-architectures-04-gpt/">Урок 4. GPT-2 с нуля и маленький GPT, который учится шахматам →</a></p>

{% endraw %}
