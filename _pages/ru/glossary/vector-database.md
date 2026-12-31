---
layout: term
permalink: /ru/glossary/vector-database/
term: vector-database
title: "Векторная база данных"
aka: "Vector database, pgvector, Qdrant, Milvus"
seo_title: "Векторная база данных, хранилище с поиском по смыслу"
seo_description: "Векторная база хранит тексты и картинки как списки чисел и находит похожие. Как она ищет среди миллионов, как работают фильтры и когда она не нужна, с кодом."
answer: "Векторная база данных — это хранилище, которое находит похожее по смыслу, тогда как обычная база ищет точные совпадения. Тексты, картинки или звуки нейросеть заранее превращает в векторы, списки из сотен чисел, причём похожие вещи получают похожие списки. База хранит их вместе с оригиналами и быстро находит самые близкие к вопросу."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Поиск по 57 986 статьям вообще без базы, со сравнением всех векторов"
sources:
  - "Johnson, J., Douze, M., & Jégou, H. (2017). [Billion-scale similarity search with GPUs](https://arxiv.org/abs/1702.08734). IEEE Transactions on Big Data."
  - "[pgvector: open-source vector similarity search for Postgres](https://github.com/pgvector/pgvector)."
near: [hnsw, vector-index, embedding, chunking]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-vector-database.png
og_image_alt: "Векторная база данных, хранилище с поиском по смыслу"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/vector-database.liquid %}

## Что хранится в векторной базе

У каждой записи три части.

| Часть | Пример |
|---|---|
| Вектор | 384 числа, которые нейросеть сделала из текста |
| Оригинал | сам текст или ссылка на файл |
| Метки | дата, автор, язык, кому можно читать |

Сеть, которая превращает тексты в векторы, называют энкодером, а сами векторы — [эмбеддингами](/glossary/embedding/). Вопрос проходит через ту же сеть, и база находит ближайшие к нему векторы. Чаще всего так ищут документы, по которым потом отвечает языковая модель. Весь этот приём называют [RAG](/glossary/rag/).

## Как она ищет среди миллионов

Самый простой способ — сравнить вопрос с каждым вектором. На сто тысяч записей уходят сотые доли секунды, и ничего хитрее не нужно.

Когда записей миллионы, строят [индекс](/glossary/vector-index/), заранее составленный указатель, с которым проверять приходится лишь малую часть векторов. Самый популярный называется [HNSW](/glossary/hnsw/). Близкого соседа такой поиск иногда пропускает, зато он в десятки, а на больших базах и в сотни раз быстрее.

## Поиск с фильтром

Искать сразу по всему нужно редко. Обычно есть условие: только март, только документы на английском, только то, что можно видеть этому сотруднику. Проверить его можно до поиска или после, и от этого зависит, найдётся ли хоть что-нибудь.

Наша программа создаёт 10 000 писем со случайными векторами и случайными месяцами и двумя способами ищет десять ближайших среди мартовских.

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

В первом случае (*search, then keep March*, «поиск, потом оставить март») нашлись десять ближайших из всех писем, и мартовских среди них не оказалось. На март приходится примерно каждое двенадцатое письмо, поэтому в другой раз могло бы уцелеть одно или два. Во втором (*take March, then search*, «взять март, потом искать») искали уже среди мартовских, поэтому результатов десять.

Второй способ хорош, пока писем мало. Программа сравнила вопрос со всеми мартовскими подряд, а на миллионах записей это долго. Индекс тут не выручит, он построен сразу по всем месяцам. Поэтому хорошие векторные базы проверяют условие прямо во время поиска по индексу. Когда будете выбирать, проверьте именно это, на условии, которому отвечает мало записей.

## Нужна ли отдельная база

Искать умеет и маленькая программа вроде нашей. База вдобавок позволяет добавлять и удалять записи, не перестраивая всё заново, не теряет данные при перезапуске и обслуживает сразу много программ. Нужно это не всем.

| Ситуация | Что подойдёт |
|---|---|
| Примерно до ста тысяч записей | массив в памяти и проверка всех подряд |
| Данные уже лежат в PostgreSQL | расширение pgvector |
| Миллионы записей, большая нагрузка | Qdrant, Milvus, Weaviate |
| Исследование, данные не меняются | библиотека FAISS |

Качество поиска зависит в основном от энкодера и от того, как документы [нарезали на куски](/glossary/chunking/). Если поиск находит не то, смена базы обычно не помогает.

Может помочь смена энкодера, но тогда все записи придётся вычислить заново. Векторы, сделанные разными энкодерами, сравнивать нельзя.
