---
layout: term
permalink: /ru/glossary/vector-database/
term: vector-database
title: "Векторная база данных"
aka: "Vector database, pgvector, Qdrant, Milvus"
seo_title: "Векторная база данных, хранилище с поиском по смыслу"
seo_description: "Векторная база хранит тексты и картинки как списки чисел и находит похожие. Что она умеет, кроме поиска, как работают фильтры и когда она не нужна, с кодом."
answer: "Векторная база данных — это хранилище, которое умеет находить похожее по смыслу. Тексты, картинки или звуки нейросеть заранее превращает в векторы, списки из сотен чисел, причём похожие вещи получают похожие списки. База хранит их вместе с оригиналами и быстро находит самые близкие к вопросу. Обычная база ищет точные совпадения, а эта ближайшие. Чаще всего её используют, чтобы находить документы для языковой модели."
draw:
  label: "Сколько из десяти результатов осталось, когда нужны были только письма за март. Сначала поиск, потом отбор, 0. Сначала отбор, потом поиск, 10."
  rows:
    - { name: "сначала поиск", width: 0, text: "0 из 10", rest: true }
    - { name: "сначала отбор", width: 100, text: "10 из 10" }
  note: "Нужны были десять ближайших писем, но только за март. Если сначала найти десять ближайших из всех, а потом выбросить остальные месяцы, в нашем примере не останется ни одного. Если сначала отобрать март, найдутся все десять."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Поиск по 57 986 статьям вообще без базы, со сравнением всех векторов"
sources:
  - "Johnson, J., Douze, M., & Jégou, H. (2017). [Billion-scale similarity search with GPUs](https://arxiv.org/abs/1702.08734). IEEE Transactions on Big Data."
  - "[pgvector: open-source vector similarity search for Postgres](https://github.com/pgvector/pgvector)."
near: [hnsw, vector-index, embedding, chunking]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-vector-database.png
og_image_alt: "Векторная база данных, хранилище с поиском по смыслу"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Что в ней хранится

У каждой записи три части.

| Часть | Пример |
|---|---|
| Вектор | 384 числа, которые нейросеть сделала из текста |
| Оригинал | сам текст или ссылка на файл |
| Метки | дата, автор, язык, кому можно читать |

Сеть, которая превращает тексты в векторы, называют энкодером, а сами векторы — [эмбеддингами](/glossary/embedding/). Вопрос проходит через ту же сеть, и база находит ближайшие к нему векторы.

## Как она ищет быстро

Самый простой способ — сравнить вопрос с каждым вектором. На сто тысяч записей уходят сотые доли секунды, и ничего хитрее не нужно.

Когда записей миллионы, строят [индекс](/glossary/vector-index/), структуру, благодаря которой проверять приходится лишь малую часть векторов. Самый популярный называется [HNSW](/glossary/hnsw/). Такой поиск иногда пропускает близкого соседа, зато он в десятки, а на больших базах и в сотни раз быстрее.

## Что она умеет, кроме поиска

Искать сразу по всему нужно редко. Обычно есть условие, только март, только документы на английском, только то, что можно видеть этому сотруднику. И важно, когда это условие проверяют.

Наша программа создаёт 10 000 писем со случайными векторами и случайными месяцами и ищет десять ближайших среди мартовских. Она делает это двумя способами.

```python
import sqlite3
import numpy as np

rng = np.random.default_rng(0)
vectors = rng.normal(size=(10_000, 64)).astype(np.float32)          # stand for the vectors of 10,000 emails
vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
months = rng.integers(1, 13, 10_000)

base = sqlite3.connect(":memory:")
base.execute("CREATE TABLE emails (id INTEGER PRIMARY KEY, month INTEGER, vector BLOB)")
base.executemany("INSERT INTO emails VALUES (?, ?, ?)",
                 [(i, int(m), v.tobytes()) for i, (m, v) in enumerate(zip(months, vectors))])

def nearest(question, rows, k=10):
    ids = [i for i, _ in rows]
    table = np.stack([np.frombuffer(v, np.float32) for _, v in rows])
    return [ids[j] for j in np.argsort(-table @ question)[:k]]

question = rng.normal(size=64).astype(np.float32)
march = {i for i, in base.execute("SELECT id FROM emails WHERE month = 3")}

found = nearest(question, base.execute("SELECT id, vector FROM emails").fetchall())
print("search, then keep March:", len([i for i in found if i in march]), "of 10")
found = nearest(question, base.execute("SELECT id, vector FROM emails WHERE month = 3").fetchall())
print("take March, then search:", len([i for i in found if i in march]), "of 10")
```

<pre class="gl-out" markdown="0"><code>search, then keep March: 0 of 10
take March, then search: 10 of 10</code></pre>

В первом случае (*search, then keep March*, «поиск, потом оставить март») нашлись десять ближайших из всех писем, и мартовских среди них не оказалось. За март примерно каждое двенадцатое письмо, поэтому в другой раз могло бы остаться одно или два. Во втором (*take March, then search*, «взять март, потом искать») сначала отобрали письма за март, а искали уже среди них, поэтому результатов десять.

Наша программа после отбора сравнила вопрос со всеми мартовскими письмами. Когда записей миллионы, это долго, а индекс построен сразу по всем. Поэтому хорошие векторные базы проверяют условие прямо во время поиска по индексу. Когда будете выбирать, проверьте именно это, на условии, которому отвечает мало записей.

Ещё база позволяет добавлять и удалять записи, не перестраивая всё заново, не теряет данные при перезапуске и обслуживает сразу много программ.

## Нужна ли отдельная база

| Ситуация | Что подойдёт |
|---|---|
| Примерно до ста тысяч записей | массив в памяти и проверка всех подряд |
| Данные уже лежат в PostgreSQL | расширение pgvector |
| Миллионы записей, большая нагрузка | Qdrant, Milvus, Weaviate |
| Исследование, данные не меняются | библиотека FAISS |

Качество поиска зависит в основном от энкодера и от того, как документы [нарезали на куски](/glossary/chunking/). Если поиск находит не то, смена базы обычно не помогает.

И ещё одно. Векторы, сделанные разными энкодерами, сравнивать нельзя, поэтому при смене энкодера все записи придётся вычислить заново.
