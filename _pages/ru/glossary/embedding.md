---
layout: term
permalink: /ru/glossary/embedding/
term: embedding
title: Эмбеддинг
aka: Embedding, векторное представление, вектор слова
seo_title: Эмбеддинги простыми словами, карта слов GPT-2
seo_description: "Что такое эмбеддинг, как измерить близость слов и правда ли король минус мужчина плюс женщина даёт королеву. Карта слов GPT-2, которую можно потрогать."
answer: Эмбеддинг — это место слова на карте смысла, записанное строкой чисел. Слова, которые живут в похожих фразах, оказываются рядом. Никто их туда не расставлял, модель разложила их сама, пока училась угадывать следующее слово.
play:
  near: Ближе всего к слову
  note: 54 слова из словаря GPT-2. Нажмите на слово, и линии приведут к пяти самым близким. Карта плоская, а в модели у слова 768 координат, поэтому линии иногда тянутся мимо ближнего соседа к дальнему. Близость посчитана по всем 768 числам, единица значит полное совпадение.
draw:
  label: "Семь стран и их столицы на карте GPT-2. Стрелки от страны к столице идут почти параллельно."
  note: "Семь стран и их столицы, векторы GPT-2. Из 768 чисел посчитаны два, по которым эти слова различаются сильнее всего. Географию никто не преподавал, а стрелки всё равно смотрят в одну сторону."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Таблица эмбеддингов на своём месте, на входе в трансформер"
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Как по эмбеддингам ищут статьи, и чем это лучше поиска по словам"
sources:
  - "Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). [Efficient estimation of word representations in vector space](https://arxiv.org/abs/1301.3781). arXiv."
  - "Mikolov, T., Yih, W., & Zweig, G. (2013). [Linguistic regularities in continuous space word representations](https://aclanthology.org/N13-1090/). NAACL."
  - "Nissim, M., van Noord, R., & van der Goot, R. (2020). [Fair is better than sensational: man is to doctor as woman is to doctor](https://arxiv.org/abs/1905.09866). *Computational Linguistics*, 46(2), 487–497."
  - "Firth, J. R. (1957). A synopsis of linguistic theory, 1930–1955. *Studies in Linguistic Analysis*, 1–32."
near: [token, cosine-similarity, bi-encoder, hnsw, positional-encoding]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-embedding.png
og_image_alt: Эмбеддинги простыми словами, карта слов GPT-2
last_modified_at: 2026-12-29
---

{% include glossary/embedding.liquid %}

## Откуда у числа смысл

Модель не умеет работать со словом «кофе». Ей нужны числа, поэтому каждому токену, то есть слову или кусочку слова, выдают строку чисел, в GPT-2 их 768. До обучения они случайные, и кофе с понедельником соседствует так же охотно, как с чаем.

Потом модель читает. Каждый раз, когда она ошибается в следующем слове, строки чуть сдвигаются. Кофе и чай стоят в одних и тех же фразах, их пьют, заваривают, проливают на клавиатуру, поэтому и сдвигает их в одну сторону. Через сорок гигабайт текста они соседи.

Лингвист Джон Фёрс сказал об этом в 1957 году, когда никаких нейросетей в помине не было: слово узнаёшь по компании, которую оно водит.

## Как измерить близость

$$\cos(a, b) = \frac{a \cdot b}{\lVert a \rVert \, \lVert b \rVert}$$

Здесь $$a$$ и $$b$$ — векторы двух слов. Косинус угла между ними зависит только от направления. Одинаковое направление даёт единицу, перпендикулярное ноль. Длина вектора в расчёт не идёт, она часто говорит лишь о том, насколько слово частое.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
table = model.transformer.wte.weight.detach()
print(table.shape)
table = table - table.mean(0)           # take away what all words share
table = table / table.norm(dim=1, keepdim=True)
vector = lambda word: table[tokenizer.encode(" " + word)[0]]

def near(arrow, n=4):
    scores, ids = (table @ (arrow / arrow.norm())).topk(n)
    return [f"{tokenizer.decode(k).strip()} {s:.2f}"
            for s, k in zip(scores, ids)]

print(near(vector("coffee")))
print(near(vector("king") - vector("man") + vector("woman")))
print(near(vector("Berlin") - vector("Germany") + vector("Russia")))
```

<pre class="gl-out" markdown="0"><code>torch.Size([50257, 768])
['coffee 1.00', 'Coffee 0.70', 'espresso 0.53', 'tea 0.52']
['king 0.69', 'queen 0.62', 'Queen 0.49', 'princess 0.48']
['Moscow 0.71', 'Russia 0.65', 'Berlin 0.58', 'Russian 0.57']</code></pre>

## Король, мужчина, женщина

Самый знаменитый фокус эмбеддингов: взять короля, вычесть мужчину, прибавить женщину и получить королеву. Посмотрите на последнюю строчку вывода. Ближе всего к ответу по-прежнему король, королева только вторая.

Так почти всегда и бывает. В статьях и в программах для работы с эмбеддингами исходные слова принято молча выбрасывать из ответа, и тогда королева выходит на первое место. Берлин минус Германия плюс Россия даёт Москву безо всяких поблажек. Значит, направление «столица» в этих числах правда есть, а фокус с королевой показывают чуть красивее, чем он выходит на деле.

{% include glossary/embedding-capitals.liquid %}

## Одно слово, два смысла

У слова *bank* в таблице одна строка, а значений два, банк и берег. Соседи у него сплошь денежные: *banks*, *banking*, *financial*. Реки не видно, в интернете о ней пишут реже, чем о кредитах.

Выручает контекст. Таблица стоит только на входе, а дальше [самовнимание](/glossary/self-attention/) подмешивает соседей по фразе, и к последнему слою у *bank* возле слова *river* уже совсем другой вектор.

## Какие бывают

| Что кодируют | Для чего |
|---|---|
| Токен | вход любой языковой модели |
| Фразу или абзац | поиск по смыслу, [RAG](/glossary/rag/), поиск дублей |
| Картинку | поиск картинок по описанию, как в [CLIP](/blog/2026/transformer-architectures-12-clip/) |
| Человека или товар | рекомендации |

Сравнивать можно только векторы одной модели. У другой своя карта, и север на ней может быть где угодно.
