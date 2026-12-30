---
layout: term
permalink: /ru/glossary/colbert/
term: colbert
title: "ColBERT"
aka: "Позднее взаимодействие, late interaction, MaxSim"
seo_title: "ColBERT, поиск с вектором для каждого слова"
seo_description: "ColBERT хранит вектор для каждого слова документа и подбирает пару каждому слову вопроса. Как считается MaxSim, сколько памяти это требует и когда нужно."
answer: "ColBERT — это способ поиска по смыслу, при котором каждое слово документа получает свой вектор, то есть список чисел. Обычно такой вектор один на весь текст. Когда приходит вопрос, для каждого его слова находят самое похожее слово документа и складывают эти сходства. Так поиск видит подробности, которые теряются в одном общем векторе, а векторы документов всё равно можно посчитать заранее, ещё до вопроса. Цена — память, векторов становится в сотню раз больше."
draw:
  label: "Пары, которые слова вопроса «дешёвые рейсы в Рим» нашли в тексте «Низкие цены на авиабилеты в Рим». cheap и Low 0,63, flights и plane 0,76, to и to 0,93, Rome и Rome 0,98."
  rows:
    - { name: "cheap → Low", width: 63, text: "0,63", rest: true }
    - { name: "flights → plane", width: 76, text: "0,76" }
    - { name: "to → to", width: 93, text: "0,93", rest: true }
    - { name: "Rome → Rome", width: 98, text: "0,98" }
  note: "Какие слова текста «Low prices on plane tickets to Rome» («Низкие цены на авиабилеты в Рим») оказались больше всего похожи на слова вопроса «cheap flights to Rome» («дешёвые рейсы в Рим»). Сумма четырёх чисел — это оценка текста, 3,31 (сами числа округлены)."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Как ColBERT ищет по 58 тысячам статей и сколько памяти ему нужно"
sources:
  - "Khattab, O., & Zaharia, M. (2020). [ColBERT: efficient and effective passage search via contextualized late interaction over BERT](https://arxiv.org/abs/2004.12832). SIGIR."
  - "Santhanam, K., Khattab, O., Saad-Falcon, J., Potts, C., & Zaharia, M. (2021). [ColBERTv2: effective and efficient retrieval via lightweight late interaction](https://arxiv.org/abs/2112.01488). NAACL 2022."
near: [bi-encoder, cross-encoder, cosine-similarity, vector-index]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-colbert.png
og_image_alt: "ColBERT, поиск с вектором для каждого слова"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Как считается оценка

$$S(q, d) = \sum_{i \in q} \max_{j \in d} \cos(q_i, d_j)$$

Здесь $$S$$ — оценка документа, $$q$$ — вопрос, $$d$$ — документ, $$q_i$$ — вектор слова номер $$i$$ в вопросе, а $$d_j$$ — вектор слова $$j$$ в документе. [Косинус](/glossary/cosine-similarity/) показывает, насколько они похожи, у векторов одного направления он равен 1. Для каждого слова вопроса берут самый большой косинус (*max*), а потом все их складывают. Это называют MaxSim.

Посчитаем её для вопроса «дешёвые рейсы в Рим» и трёх текстов, всё на английском. Для векторов мы взяли часть сети-переводчика, ту, что читает предложение и делает вектор для каждого слова с учётом соседей.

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

После суммы каждого текста перечислены пары. В первом слово *cheap* («дешёвые») нашло *Low* («низкие»), а *flights* («рейсы») нашло *plane* («самолёт»), хотя слова не совпадают. Во втором, «История древнего Рима», похож только *Rome*. В третьем, «Дешёвая обувь в центре города», есть слово *Cheap*, программа разрезала его на куски, поэтому видно *Che*, но нет ни рейсов, ни Рима. Самую высокую оценку получил нужный текст.

## Между двумя крайностями

| | Что хранят для документа | Точность обычно | Скорость |
|---|---|---|---|
| [Би-энкодер](/glossary/bi-encoder/) | один вектор | ниже | очень быстро |
| ColBERT | вектор для каждого слова | посередине | быстро |
| [Кросс-энкодер](/glossary/cross-encoder/) | ничего, каждый раз читает заново | выше | медленно |

Би-энкодер сравнивает вопрос и документ, только когда каждый уже сжат в один вектор. Кросс-энкодер — это сеть, которая читает вопрос и документ вместе, как один текст, поэтому сопоставляет их слова с самого начала. В ColBERT слова встречаются в самом конце, когда все векторы готовы, поэтому способ называют поздним взаимодействием.

Название составлено из *contextualized late interaction over BERT*, «позднее взаимодействие с учётом контекста поверх BERT». BERT — это нейросеть, которая читает текст и делает вектор для каждого слова, в ColBERT её обучили для поиска. Предложили его в 2020 году Омар Хаттаб и Матей Захария из Стэнфорда.

## Сколько это стоит

В нашем уроке 57 986 научных статей превратились почти в 8 миллионов векторов, примерно по 138 на статью. Они заняли 2 ГБ, а у простой модели с одним вектором на статью вышло 45 МБ. Мы хранили векторы без сжатия. Вторая версия способа, ColBERTv2, умеет сжимать их в 6–10 раз.

Что до качества, у ColBERTv2 нужная статья была среди первых пяти для 47 % вопросов. У обычного би-энкодера 42 %, а после десяти минут дообучения на этих же статьях 51 %. Сам ColBERTv2 мы на них не доучивали. Поэтому, прежде чем платить памятью, попробуйте простую модель, подогнанную под ваши тексты.

## Когда его брать

ColBERT хорош для точных вопросов с несколькими условиями, например «красная непромокаемая куртка для ребёнка». Каждое условие находит своё слово. Ещё он показывает, почему документ нашёлся, ведь пары слов видны.

Похожая идея работает и для картинок со страницами. Каждый маленький участок страницы получает свой вектор, и вопрос находит нужное место в таблице или на чертеже.
