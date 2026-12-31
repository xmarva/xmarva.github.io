---
layout: term
permalink: /ru/glossary/colbert/
term: colbert
title: "ColBERT"
aka: "Позднее взаимодействие, late interaction, MaxSim"
seo_title: "ColBERT, поиск с вектором для каждого слова"
seo_description: "ColBERT хранит вектор для каждого слова документа и подбирает пару каждому слову вопроса. Как считается MaxSim, сколько памяти это требует и когда нужно."
answer: "ColBERT — это способ поиска по смыслу, при котором каждое слово документа получает свой вектор, то есть список чисел. Обычно вектор один на весь текст, и подробности в нём теряются. Здесь каждое слово вопроса находит в документе самое похожее, и эти сходства складывают. Векторы документов готовят заранее, но хранить их нужно в сотню раз больше."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Как ColBERT ищет по 58 тысячам статей и сколько памяти ему нужно"
sources:
  - "Khattab, O., & Zaharia, M. (2020). [ColBERT: efficient and effective passage search via contextualized late interaction over BERT](https://arxiv.org/abs/2004.12832). SIGIR."
  - "Santhanam, K., Khattab, O., Saad-Falcon, J., Potts, C., & Zaharia, M. (2021). [ColBERTv2: effective and efficient retrieval via lightweight late interaction](https://arxiv.org/abs/2112.01488). NAACL 2022."
near: [bi-encoder, cross-encoder, cosine-similarity, vector-index]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-colbert.png
og_image_alt: "ColBERT, поиск с вектором для каждого слова"
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/colbert.liquid %}

## Как слова вопроса находят себе пару

Тому, кто ищет «дешёвые рейсы в Рим», подойдёт текст «Низкие цены на авиабилеты в Рим». Из важных слов совпал только город, но у остальных есть пары, близкие по смыслу. ColBERT находит такие пары и складывает, насколько каждая хороша.

$$S(q, d) = \sum_{i \in q} \max_{j \in d} \cos(q_i, d_j)$$

У слова номер $$i$$ в вопросе $$q$$ есть вектор $$q_i$$, а у слова $$j$$ в документе $$d$$ вектор $$d_j$$. Насколько они похожи, показывает [косинус](/glossary/cosine-similarity/), у векторов одного направления он равен 1. Для каждого слова вопроса берут самый большой косинус (*max*), то есть лучшую пару, и складывают их в оценку документа $$S$$. Это называют MaxSim.

Посчитаем такую оценку для нашего вопроса и трёх текстов, всё на английском. Векторы сделает часть сети-переводчика, та, что читает предложение и даёт каждому слову вектор с учётом соседей.

```python
import torch
from transformers import AutoTokenizer, MarianMTModel

name = "Helsinki-NLP/opus-mt-en-ru"
tokenizer, encoder = AutoTokenizer.from_pretrained(name), MarianMTModel.from_pretrained(name).get_encoder().eval()

def words(text):                                          # a vector for every token
    ids = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        v = encoder(**ids).last_hidden_state[0, :-1]
    return tokenizer.convert_ids_to_tokens(ids.input_ids[0])[:-1], torch.nn.functional.normalize(v, dim=-1)

tokens, Q = words("cheap flights to Rome")
for text in ("Low prices on plane tickets to Rome", "The history of ancient Rome", "Cheap shoes in the city centre"):
    names, D = words(text)
    best, place = (Q @ D.T).max(dim=1)                    # the best partner for every word of the question
    print(f"{best.sum():.2f}  {text}")
    print("      " + ", ".join(f"{t.strip('▁')}→{names[p].strip('▁')} {s:.2f}" for t, p, s in zip(tokens, place, best)))
```

<pre class="gl-out" markdown="0"><code>3.31  Low prices on plane tickets to Rome
      cheap→Low 0.63, flights→plane 0.76, to→to 0.93, Rome→Rome 0.98
2.31  The history of ancient Rome
      cheap→ancient 0.42, flights→of 0.45, to→of 0.55, Rome→Rome 0.90
2.28  Cheap shoes in the city centre
      cheap→Che 0.69, flights→in 0.46, to→in 0.66, Rome→city 0.48</code></pre>

Под оценкой каждого текста перечислены пары. В первом слово *cheap* («дешёвые») нашло *Low* («низкие»), а *flights* («рейсы») нашло *plane* («самолёт»). Во втором, «История древнего Рима», похож только *Rome*. В третьем, «Дешёвая обувь в центре города», есть *Cheap* (программа разрезала его на куски, поэтому видно *Che*), но нет ни рейсов, ни Рима. Самую высокую оценку получил нужный текст.

## Между би-энкодером и кросс-энкодером

| | Что хранят для документа | Точность обычно | Скорость |
|---|---|---|---|
| [Би-энкодер](/glossary/bi-encoder/) | один вектор | ниже | очень быстро |
| ColBERT | вектор для каждого слова | посередине | быстро |
| [Кросс-энкодер](/glossary/cross-encoder/) | ничего, каждый раз читает заново | выше | медленно |

Разница в том, когда слова вопроса встречаются со словами документа. У би-энкодера они не встречаются вовсе, он сравнивает готовые векторы, по одному на текст. Кросс-энкодер читает вопрос и документ вместе, как один текст, и сопоставляет их слова с самого начала. В ColBERT слова встречаются в самом конце, когда все векторы готовы, поэтому способ называют поздним взаимодействием.

Отсюда и название, *contextualized late interaction over BERT*, «позднее взаимодействие с учётом контекста поверх BERT». [BERT](/glossary/bert/) — это нейросеть, которая читает текст и делает вектор для каждого слова, в ColBERT её обучили для поиска. ColBERT предложили в 2020 году Омар Хаттаб и Матей Захария из Стэнфорда.

## Сколько памяти нужно ColBERT

В нашем [уроке о поиске](/blog/2026/transformer-architectures-03-search/) 57 986 научных статей превратились почти в 8 миллионов векторов, примерно по 138 на статью. Они заняли 2 ГБ, а у простой модели с одним вектором на статью вышло 45 МБ. Правда, мы хранили векторы без сжатия, хотя ColBERTv2, вторая версия способа, которую мы и брали, умеет сжимать их в 6–10 раз.

За эту память ColBERTv2 поставил нужную статью в первую пятёрку для 47 % вопросов, а обычный би-энкодер для 42 %. Но после десяти минут дообучения на этих же статьях би-энкодер дошёл до 51 %. Сам ColBERTv2 мы на них не доучивали, и всё же, прежде чем платить памятью, попробуйте простую модель, подогнанную под ваши тексты.

## Для каких вопросов нужен ColBERT

Он хорош для точных вопросов с несколькими условиями, например «красная непромокаемая куртка для ребёнка». Каждое условие находит своё слово. Заодно видно, почему документ нашёлся, ведь пары слов можно посмотреть.

Похожая идея работает и для снимков страниц. Каждый маленький участок страницы получает свой вектор, и вопрос находит нужное место в таблице или на чертеже.
