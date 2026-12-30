---
layout: term
permalink: /ru/glossary/bi-encoder/
term: bi-encoder
title: "Би-энкодер"
aka: "Bi-encoder, Sentence-BERT, SBERT"
seo_title: "Би-энкодер, нейросеть для поиска по смыслу"
seo_description: "Би-энкодер отдельно превращает вопрос и каждый документ в векторы, поэтому поиск занимает мгновение. Как он устроен, где ошибается и что дал Sentence-BERT."
answer: "Би-энкодер — это нейросеть, которая читает вопрос и документ отдельно и превращает каждый в вектор, то есть список чисел. Если списки похожи, документ подходит к вопросу. Главная выгода в том, что документы можно прочитать один раз и заранее. Когда приходит вопрос, прочитать нужно только его, а сравнение готовых списков занимает доли секунды даже для десятков тысяч документов. Так работает поиск по смыслу."
draw:
  label: "Сколько времени нужно, чтобы найти самую похожую пару среди 10 000 предложений. 65 часов, если сеть читает каждую пару вместе, 5 секунд с би-энкодером."
  rows:
    - { name: "читает парами", width: 100, text: "65 часов", rest: true }
    - { name: "би-энкодер", width: 1, text: "5 секунд" }
  note: "Сколько времени нужно, чтобы найти самую похожую пару среди 10 000 предложений. Если сеть читает оба предложения вместе, нужно пройти 50 миллионов пар. Би-энкодер читает каждое предложение один раз. Числа из статьи о Sentence-BERT."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Как такую сеть учат искать научные статьи"
sources:
  - "Reimers, N., & Gurevych, I. (2019). [Sentence-BERT: sentence embeddings using Siamese BERT-networks](https://arxiv.org/abs/1908.10084). EMNLP."
near: [cross-encoder, cosine-similarity, contrastive-learning, vector-index]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-bi-encoder.png
og_image_alt: "Би-энкодер, нейросеть для поиска по смыслу"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Прочитать заранее, сравнить потом

Поиск с би-энкодером состоит из двух частей.

**Заранее.** Сеть, которую называют энкодером, читает каждый документ и записывает его вектор. Для больших библиотек это может занять часы, но делается один раз.

**Когда пришёл вопрос.** Та же сеть читает вопрос и делает из него вектор. Потом этот вектор сравнивают со всеми готовыми, обычно по [косинусу](/glossary/cosine-similarity/), и берут ближайшие.

Приставка «би» значит «два», потому что входов два, вопрос и документ. Обычно оба читает одна и та же сеть.

## Маленький поиск

У нас шесть правил музея и три вопроса, все на английском. Для векторов мы взяли часть сети, которая переводит с английского на русский, ту часть, что читает предложение. Вектор предложения — это среднее векторов его слов.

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

Вопросы такие: «Можно привести щенка?», «Нужно ли платить за маленького сына?» и «Где выпить чего-нибудь горячего?». Первые два нашли нужные правила, «Собакам вход запрещён» и «Дети до семи лет проходят бесплатно», хотя слова «щенок» и «собаки» разные, как и «сын» и «дети». Третий нашёл не то, правило о съёмке со вспышкой, хотя правило о кафе в списке есть.

Число — это косинус. Перед сравнением программа вычитает из каждого вектора средний по всем правилам. Без этого у любых двух предложений здесь выходит от 0,7 до 0,8, и разницу трудно заметить. Нашу сеть учили переводить, а сравнивать предложения её никто не учил, поэтому она и ошиблась в третьем вопросе.

## Зачем его учат специально

У обычной языковой сети есть векторы для слов, но по их среднему трудно понять, похожи ли предложения. В нашем уроке о поиске сеть MiniLM, взятая как есть, не нашла в библиотеке из 57 986 статей почти ничего. После десяти минут обучения на парах «заголовок и аннотация» нужная статья была среди первых пяти в 32 % случаев.

Такое обучение называют [контрастивным](/glossary/contrastive-learning/). Сети дают пары текстов, которые подходят друг другу, и поправляют её так, чтобы их векторы сближались, а векторы чужих текстов расходились.

В 2019 году Нильс Раймерс и Ирина Гуревич превратили в би-энкодер известную сеть BERT и назвали её Sentence-BERT. Учили её на парах предложений, для которых люди отметили, следует ли одно из другого. Авторы выложили готовые модели и библиотеку, и поиск по смыслу стало гораздо проще сделать самому.

## Где он слабее

Целый документ нужно уместить в один список из нескольких сотен чисел, и подробности теряются. У предложений «Собака укусила игрока» и «Игрок укусил собаку» векторы почти одинаковые.

| | Би-энкодер | [Кросс-энкодер](/glossary/cross-encoder/) |
|---|---|---|
| Как читает | вопрос и документ по отдельности | оба вместе |
| Что готовят заранее | все документы | ничего |
| Скорость | десятки тысяч документов за доли секунды | десятки на вопрос |
| Точность | ниже | выше |

Поэтому их часто используют вместе. Би-энкодер быстро отбирает несколько десятков документов, а кросс-энкодер расставляет их по порядку. Это называют [переранжированием](/glossary/reranking/).
