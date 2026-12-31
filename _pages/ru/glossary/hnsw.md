---
layout: term
permalink: /ru/glossary/hnsw/
term: hnsw
title: HNSW
aka: Hierarchical navigable small world, поиск ближайших соседей
seo_title: HNSW, как векторная база находит ближайшее за миллисекунду
seo_description: "Как устроен граф HNSW и на что влияют ef и M. Картинка, где можно самому выбрать точку и посмотреть на поиск, и опыт на 49 754 векторах GPT-2."
answer: "HNSW — это способ быстро найти среди множества векторов, то есть списков чисел, самые близкие к заданному. Он заранее раскладывает векторы по этажам и связывает каждый с несколькими соседями. Поиск начинает сверху, где векторов мало и шаги длинные, а внизу подходит к цели вплотную. Большую часть векторов он даже не проверяет, поэтому ближайший иногда пропускает."
play:
  picture: Граф из 220 точек и путь поиска по нему
  compared: Проверено точек
  all: Всего точек
  hit: Нашлась ближайшая
  found: да
  missed: нет
  ask: Спросить в другом месте
  note: Нажмите на картинку, и поиск пойдёт к этому месту. Крупные точки живут на верхних этажах, туда заходят в начале. Ползунок ef говорит, сколько лучших находок поиск держит в уме. Если поиск застрял рядом с целью, прибавьте ef.
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Поиск по статьям, где все 64 183 вектора ещё проверяют подряд"
sources:
  - "Malkov, Y. A., & Yashunin, D. A. (2016). [Efficient and robust approximate nearest neighbor search using hierarchical navigable small world graphs](https://arxiv.org/abs/1603.09320). *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 42(4), 824–836."
  - "[hnswlib](https://github.com/nmslib/hnswlib)."
near: [vector-index, cosine-similarity, bi-encoder, rag]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-hnsw.png
og_image_alt: HNSW, как векторная база находит ближайшее за миллисекунду
last_modified_at: 2026-12-30
---

{% include glossary/hnsw.liquid %}

## Как поиск спускается по этажам

Тексты и картинки для поиска превращают в [векторы](/glossary/embedding/), и у похожих они близки. HNSW раскладывает эти векторы, как точки, по этажам. Каждому новому вектору самый верхний этаж назначают случайно, причём высокие выпадают редко. Вектор попадает на этот этаж и на все, что ниже, поэтому наверху векторов совсем мало, а внизу лежат все. На каждом своём этаже вектор запоминает несколько ближайших соседей, и такую сеть из точек и связей называют графом.

Поиск каждый раз переходит к тому соседу, который ближе к вопросу, а когда ближе уже никого нет, спускается этажом ниже. Так едут по незнакомому адресу, сначала по трассе, потом по улицам, и только во дворе смотрят на номера домов.

Посмотрим, сколько это экономит, на словаре небольшой языковой модели GPT-2. Для 503 слов найдём по десять ближайших среди 49 754 остальных, сначала полным перебором, потом через HNSW.

```python
import time
import hnswlib, numpy as np
from transformers import AutoModelForCausalLM

V = AutoModelForCausalLM.from_pretrained("gpt2").transformer.wte.weight.detach().numpy()
V = V / np.linalg.norm(V, axis=1, keepdims=True)              # 50,257 vectors of 768 numbers
V, Q = np.delete(V, np.s_[::100], axis=0), V[::100]             # 503 of them ask, the rest are searched

def ask(index):
    start = time.time(); found, _ = index.knn_query(Q, k=10, num_threads=1)
    return found, 1000 * (time.time() - start) / len(Q)

flat = hnswlib.BFIndex(space="cosine", dim=V.shape[1])
flat.init_index(max_elements=len(V)); flat.add_items(V)
true, spent = ask(flat)
print(f"every vector           {spent:.2f} ms a query")

index = hnswlib.Index(space="cosine", dim=V.shape[1])
index.init_index(max_elements=len(V), M=16, ef_construction=200)
index.add_items(V)
for ef in (10, 100, 400):
    index.set_ef(ef)
    found, spent = ask(index)
    recall = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, true)])
    print(f"ef {ef:3}  recall@10 {recall:.2f}  {spent:.2f} ms a query")
```

<pre class="gl-out" markdown="0"><code>every vector 30.49 ms a query
ef 10 recall@10 0.51 0.27 ms a query
ef 100 recall@10 0.93 1.53 ms a query
ef 400 recall@10 0.98 4.10 ms a query</code></pre>

Если проверять все векторы (*every vector*), на вопрос уходит 30 миллисекунд. HNSW при ef, равном 100 (об этой настройке ниже), тратит полторы и находит 93 % тех же соседей. Эту долю называют [полнотой](/glossary/recall/), в выводе это *recall@10*. С ef, равным 400, соседей уже 98 %, но и времени уходит больше, четыре миллисекунды.

## На что влияют ef и M

| Параметр | Что значит | Если прибавить |
|---|---|---|
| ef | сколько лучших находок держат в уме при поиске | точнее и медленнее |
| ef_construction | то же самое при постройке | граф лучше, строится дольше |
| M | сколько соседей помнит точка | точнее, больше памяти |

Как их ни крути, HNSW проверяет лишь часть точек и может пропустить ближайшую, поэтому такой поиск зовут приближённым. Зато время растёт медленно, примерно как [логарифм](/glossary/logarithm/) числа точек. Точек может стать вдесятеро больше, а шагов прибавится немного.

## Векторная база данных {#vector-database}

Сам HNSW только ищет. Хранит векторы вместе с текстами и пометками [векторная база данных](/glossary/vector-database/). Она связывает их в такой же граф (его называют [индексом](/glossary/vector-index/)) и умеет искать с условием, скажем, только среди писем за март. HNSW есть в pgvector, Qdrant, Milvus, Weaviate и библиотеке FAISS. Но пока документов меньше ста тысяч, хватит и полного перебора.
