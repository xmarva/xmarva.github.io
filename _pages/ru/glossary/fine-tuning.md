---
layout: term
permalink: /ru/glossary/fine-tuning/
term: fine-tuning
title: "Дообучение"
aka: "Fine-tuning, тонкая настройка, файнтюнинг"
seo_title: "Дообучение, как научить готовую модель новой задаче"
seo_description: "Что такое дообучение модели, чем оно отличается от обучения с нуля, что модель при этом забывает и когда хватает хорошего запроса. Пример с GPT-2."
answer: "Дообучение — это дополнительное обучение готовой модели, например языковой, на своих примерах. Модель уже прочла огромное количество текстов и знает язык, поэтому для новой задачи ей хватает сотен или тысяч примеров, а для обучения с нуля понадобились бы миллиарды слов. Так из общей модели получают ту, что сортирует письма, пишет в определённом стиле или знает термины какой-то области."
draw:
  label: "Ошибка на справочнике Python после одинакового короткого обучения. GPT-2, которая уже прочла много текстов, с 2,68 до 1,89, пустая GPT-2 с 10,57 до 5,13."
  rows:
    - { name: "готовая, до", width: 25, text: "2,68", rest: true }
    - { name: "готовая, после", width: 18, text: "1,89" }
    - { name: "пустая, до", width: 100, text: "10,57", rest: true }
    - { name: "пустая, после", width: 49, text: "5,13" }
  note: "Ошибка двух моделей на справочнике языка Python до и после одинакового короткого обучения. Готовая раньше прочла много текстов, пустая начинала со случайных чисел. Чем меньше ошибка, тем лучше модель предсказывает следующее слово."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "Дообучение модели, которая находит личные данные в документах, шаг за шагом"
  - url: /blog/2025/adapters/
    why: "Как дообучить модель, не меняя её целиком"
sources:
  - "McCloskey, M., & Cohen, N. J. (1989). [Catastrophic interference in connectionist networks: the sequential learning problem](https://doi.org/10.1016/S0079-7421%2808%2960536-8). Psychology of Learning and Motivation, 24, 109–165."
  - "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2018). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). NAACL 2019."
near: [supervised-fine-tuning, lora, adapter, pretraining]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-fine-tuning.png
og_image_alt: "Дообучение, как научить готовую модель новой задаче"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Готовая и пустая

Проверим, чего стоит прежнее обучение. Возьмём две модели одинакового устройства. Первая — GPT-2, небольшая языковая модель, которую OpenAI обучила на 40 гигабайтах текстов из интернета. Вторая устроена так же, но её веса, то есть числа, которые модель выучивает при обучении, случайные, как будто её только что создали. Обеим дадим одни и те же 240 кусков из справочника языка программирования Python, он на английском.

```python
import torch
from pydoc_data.topics import topics  # the manual that comes with Python
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
manual = tokenizer("\n".join(topics.values()), return_tensors="pt").input_ids[0]
new = manual[-4096:].view(16, 256)    # the end of the manual is for the test
manual = manual[:-4096]
story = tokenizer("The harbour was quiet that morning. Three boats had gone out "
                  "before dawn, and nobody expected them back until evening. An old "
                  "man sat on the wall and mended a net.", return_tensors="pt").input_ids

def error(model, ids):
    with torch.no_grad():
        return model(ids, labels=ids).loss.item()

def train(model, steps=60, rate=5e-5):
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    for step in range(steps):
        starts = torch.randint(0, len(manual) - 128, (4,))
        part = torch.stack([manual[s:s + 128] for s in starts])
        model(part, labels=part).loss.backward()
        optimizer.step()
        optimizer.zero_grad()

for name in ("finished GPT-2", "empty GPT-2"):
    torch.manual_seed(0)
    if name.startswith("finished"):
        model = AutoModelForCausalLM.from_pretrained("gpt2")
    else:
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained("gpt2"))
    model.eval()
    before = error(model, new), error(model, story)
    train(model)
    print(f"{name:14} the manual {before[0]:5.2f} -> {error(model, new):.2f}",
          f"  a story {before[1]:5.2f} -> {error(model, story):.2f}")
```

<pre class="gl-out" markdown="0"><code>finished GPT-2 the manual  2.68 -&gt; 1.89   a story  3.81 -&gt; 4.13
empty GPT-2    the manual 10.57 -&gt; 5.13   a story 10.86 -&gt; 9.24</code></pre>

В каждой строке ошибка на двух текстах, слева от стрелки до обучения, справа после него. Ошибка показывает, насколько плохо модель предсказывает следующее слово или его кусочек. *The manual*, «справочник», — это его конец, в наши 240 кусков он не попал. *A story*, «рассказ», — несколько предложений о лодках, в которых о программировании ничего нет. *Finished* — готовая модель, *empty* — пустая.

После обучения у готовой модели ошибка на справочнике 1,89, а у пустой 5,13. Она не дошла даже до того места, откуда первая начинала.

## Что при этом теряется

Посмотрите на рассказ. У готовой GPT-2 ошибка на нём выросла с 3,81 до 4,13. Пока модель привыкала к справочнику, с обычным рассказом она стала справляться чуть хуже.

Здесь потеря невелика, но бывает и гораздо больше. Когда из-за нового обучения модель теряет прежние умения, говорят о катастрофическом забывании. В 1989 году его описали Майкл Макклоски и Нил Коэн на маленьких сетях, которые учились складывать. Когда такую сеть научили прибавлять двойку, она разучилась прибавлять единицу. Поэтому после дообучения модель полезно проверить и на прежних задачах.

## Как это делают

Обучают модель как обычно, но с двумя отличиями.

Шаги делают меньше. [Скорость обучения](/glossary/learning-rate/) — число, которое говорит, насколько сильно модель меняется после каждой порции примеров, — берут в несколько раз ниже, чем при первом обучении, чтобы не испортить выученное.

И само обучение короче. Часто хватает нескольких проходов по примерам. Если примеров мало, а проходов много, модель заучит их наизусть, это называется [переобучением](/glossary/overfitting/).

## Какой способ выбрать

| Способ | Что меняется |
|---|---|
| Полное дообучение | все веса модели |
| [LoRA](/glossary/lora/) и [адаптеры](/glossary/adapter/) | небольшие добавки, сама модель остаётся прежней |
| Только последний слой | та часть, которая даёт ответ |

Для больших моделей обычно выбирают небольшие добавки, потому что памяти нужно гораздо меньше.

Отдельно решают, какие брать примеры. Чтобы языковая модель отвечала на вопросы, ей показывают вопросы с хорошими ответами, это называется [обучением на примерах ответов](/glossary/supervised-fine-tuning/). Проводить его можно любым из этих способов.

## Когда оно не нужно

Если задачу можно описать словами, начните с самого запроса. Объясните модели, чего вы хотите, и покажите два-три примера. На это уходят минуты.

Если модель должна знать ваши документы, которые часто меняются, лучше находить нужный отрывок и вставлять его в запрос. Это называется [RAG](/glossary/rag/).

Дообучение помогает, когда примеров много и модель должна много раз выполнять одну и ту же задачу по одним правилам или когда вместо большой модели нужна маленькая и дешёвая.
