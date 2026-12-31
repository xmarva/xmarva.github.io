---
layout: term
permalink: /ru/glossary/bi-encoder/
term: bi-encoder
title: "Би-энкодер"
aka: "Bi-encoder, Sentence-BERT, SBERT"
seo_title: "Би-энкодер, нейросеть для поиска по смыслу"
seo_description: "Би-энкодер отдельно превращает вопрос и каждый документ в векторы, поэтому поиск занимает мгновение. Как он устроен, где ошибается и что дал Sentence-BERT."
answer: "Би-энкодер — это нейросеть для поиска по смыслу. Вопрос и документ она читает отдельно и каждый превращает в вектор, то есть список чисел, а похожие списки значат, что документ подходит к вопросу. Документы можно прочитать один раз и заранее. Когда придёт вопрос, останется прочитать только его и сравнить готовые списки, а это доли секунды."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Как такую сеть учат искать научные статьи"
sources:
  - "Reimers, N., & Gurevych, I. (2019). [Sentence-BERT: sentence embeddings using Siamese BERT-networks](https://arxiv.org/abs/1908.10084). EMNLP."
near: [cross-encoder, cosine-similarity, contrastive-learning, vector-index]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-bi-encoder.png
og_image_alt: "Би-энкодер, нейросеть для поиска по смыслу"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/bi-encoder.liquid %}

## Прочитать заранее, сравнить потом

Перечитывать всю библиотеку ради каждого вопроса слишком долго, поэтому би-энкодер делит работу на две части.

**Заранее.** Сеть, которую называют энкодером, читает каждый документ и записывает его вектор. На большой библиотеке это может занять часы, но делается один раз.

**Когда пришёл вопрос.** Та же сеть делает вектор из вопроса. Его сравнивают со всеми готовыми, обычно по [косинусу](/glossary/cosine-similarity/), и берут ближайшие.

Приставка «би» значит «два», по числу входов, вопроса и документа. Сеть при этом обычно одна.

## Маленький поиск по правилам музея

У нас шесть правил музея и три вопроса, все на английском. Энкодером послужит сеть, которая переводит с английского на русский, вернее, та её половина, что читает предложение. Она даёт вектор каждому слову, а вектором предложения будет их среднее.

```python
import numpy as np, torch
from transformers import AutoTokenizer, MarianMTModel

name = "Helsinki-NLP/opus-mt-en-ru"                       # we take only the half that reads
tokenizer, encoder = AutoTokenizer.from_pretrained(name), MarianMTModel.from_pretrained(name).get_encoder().eval()

def vectors(texts):
    batch = tokenizer(texts, return_tensors="pt", padding=True)
    with torch.no_grad():
        states = encoder(**batch).last_hidden_state
    mask = batch.attention_mask[..., None]
    return ((states * mask).sum(1) / mask.sum(1)).numpy()     # the mean over the words

notes = ["The museum is closed on Mondays.", "Children under seven enter free of charge.",
         "Dogs are not allowed inside the building.", "The café on the second floor opens at ten.",
         "Taking pictures with flash is forbidden.", "The last tour begins at five in the evening."]
library = vectors(notes)                                  # done once, in advance
centre = library.mean(0)
library = (library - centre) / np.linalg.norm(library - centre, axis=1, keepdims=True)

for question in ["Can I bring my puppy?", "Do I have to pay for my little son?", "Where can I drink something hot?"]:
    q = vectors([question])[0] - centre
    scores = library @ (q / np.linalg.norm(q))
    best = scores.argmax()
    print(f"{question:38} {scores[best]:.2f}  {notes[best]}")
```

<pre class="gl-out gl-told" markdown="0"><code>Can I bring my puppy?                  0.21  Dogs are not allowed inside the building.
Do I have to pay for my little son?    0.21  Children under seven enter free of charge.
Where can I drink something hot?       0.20  Taking pictures with flash is forbidden.</code></pre>

На вопрос «Можно привести щенка?» поиск нашёл правило «Собакам вход запрещён», а на «Нужно ли платить за маленького сына?» — «Дети до семи лет проходят бесплатно». Общих слов в этих парах нет, совпал только смысл. А посетителю, который спросил, где выпить чего-нибудь горячего, достался запрет снимать со вспышкой, хотя правило о кафе в списке есть.

Число посередине — косинус. Перед сравнением программа вычитает из каждого вектора средний по всем правилам. Без этого у любых двух предложений здесь выходит от 0,7 до 0,8, и разницу трудно заметить.

## Зачем би-энкодер учат специально

Мимо кафе сеть промахнулась потому, что учили её переводить, а сравнивать предложения никто не учил. С обычной языковой сетью та же беда, векторы для слов у неё есть, но по их среднему трудно понять, похожи ли предложения. В нашем [уроке о поиске](/blog/2026/transformer-architectures-03-search/) сеть MiniLM, которую ещё не учили сравнивать предложения, не нашла в библиотеке из 57 986 статей почти ничего. После десяти минут обучения на парах «заголовок и аннотация» нужная статья была среди первых пяти в 32 % случаев.

Такое обучение называют [контрастивным](/glossary/contrastive-learning/). Сети дают пары текстов, которые подходят друг другу, и поправляют её так, чтобы их векторы сближались, а векторы чужих текстов расходились.

В 2019 году Нильс Раймерс и Ирина Гуревич превратили в би-энкодер известную сеть [BERT](/glossary/bert/) и назвали её Sentence-BERT. Учили её на парах предложений, для которых люди отметили, следует ли одно из другого. Чтобы найти самую похожую пару среди 10 000 предложений, сети, которая читает их по два сразу, понадобилось бы около 65 часов, писали авторы, а Sentence-BERT хватило примерно 5 секунд. Готовые модели и библиотеку они выложили, и поиск по смыслу стало гораздо проще сделать самому.

## Что теряется в одном векторе

За скорость расплачиваются подробностями. Целый документ нужно уместить в один список из нескольких сотен чисел, и всё туда не помещается. У предложений «Собака укусила игрока» и «Игрок укусил собаку» векторы почти одинаковые, хотя пострадавшие разные. Кросс-энкодер, сеть, которая читает вопрос вместе с документом, такое замечает, но работает намного медленнее.

| | Би-энкодер | [Кросс-энкодер](/glossary/cross-encoder/) |
|---|---|---|
| Как читает | вопрос и документ по отдельности | оба вместе |
| Что готовят заранее | все документы | ничего |
| Скорость | десятки тысяч документов за доли секунды | десятки на вопрос |
| Точность | ниже | выше |

Поэтому их часто используют вместе. Би-энкодер быстро отбирает несколько десятков документов, а кросс-энкодер расставляет их по порядку. Это называют [переранжированием](/glossary/reranking/).
