---
layout: term
permalink: /ru/glossary/perplexity/
term: perplexity
title: Перплексия
aka: Perplexity
seo_title: Перплексия языковой модели, что это такое и как её считать
seo_description: "Что такое перплексия, как её посчитать на PyTorch и почему её нельзя сравнивать у разных моделей. Формула и три фразы, которые по-разному удивили GPT-2."
answer: Перплексия показывает, насколько текст удивляет модель. Если она равна 13, модель будто на каждом шаге выбирала из тринадцати одинаково вероятных токенов, то есть слов или кусочков слов. Чем меньше число, тем лучше модель знала, что будет дальше.
play:
  kinds:
    - { id: famous, name: Гамлет }
    - { id: plain, name: Кот на коврике }
    - { id: mixed, name: Те же слова вразброс }
  says: "Токену «{token}» GPT-2 давала вероятность {p}. Сама она поставила бы «{best}»."
  same: "Токен «{token}» GPT-2 угадала, она давала ему {p}."
  value: Перплексия
  read: Модель будто выбирает из стольких вариантов
  note: Чем гуще цвет, тем больше токен удивил GPT-2. Нажмите на любой. Гамлета она явно читала, кота на коврике может себе представить, а слова вразброс приводят её в отчаяние.
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Перплексия модели-переводчика, которую обучаем с нуля"
  - url: /blog/2026/transformers-from-scratch-04-evaluation/
    why: "Как оценивают перевод, если одной функции потерь мало"
sources:
  - "Jelinek, F., Mercer, R. L., Bahl, L. R., & Baker, J. K. (1977). [Perplexity, a measure of the difficulty of speech recognition tasks](https://doi.org/10.1121/1.2016299). *Journal of the Acoustical Society of America*, 62(S1), S63."
  - "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
near: [cross-entropy, label-smoothing, softmax, bleu]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-perplexity.png
og_image_alt: Перплексия языковой модели, что это такое и как её считать
last_modified_at: 2026-12-29
---

{% include glossary/perplexity.liquid %}

## Формула

$$\text{PPL} = \exp\left(-\frac{1}{N}\sum_{i=1}^{N} \ln p(w_i \mid w_1, \dots, w_{i-1})\right)$$

Здесь $$w_i$$ — токен номер $$i$$, $$N$$ — число токенов, а $$p$$ — вероятность, которую модель давала этому токену, зная всё, что стоит до него. В показателе экспоненты получается средний штраф за токен. Его называют кросс-энтропией, и это та же функция потерь, которую уменьшают при обучении языковой модели. Поэтому отдельно считать ничего не нужно, достаточно взять от потери экспоненту.

В нашем курсе есть [модель-переводчик](/blog/2026/transformers-from-scratch-03-training/). Её потеря 1,063, значит, перплексия 2,9.

```python
import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

def perplexity(text):
    ids = tokenizer(tokenizer.bos_token + text, return_tensors="pt").input_ids
    with torch.no_grad():
        loss = model(ids, labels=ids).loss  # mean of −ln p
    return math.exp(loss)

print(f"{perplexity('To be, or not to be, that is the question.'):.1f}")
print(f"{perplexity('The cat sat on the mat and fell asleep.'):.1f}")
print(f"{perplexity('mat the asleep on and cat sat fell The.'):,.0f}")
```

<pre class="gl-out" markdown="0"><code>12.8
46.6
5,768</code></pre>

Это перплексия трёх фраз по порядку, сначала Гамлет, потом кот на коврике, потом те же слова вразброс. Последнее число больше пяти тысяч, запятая в нём отделяет тысячи.

## Как читать это число

| Перплексия | Что это значит |
|---|---|
| 1 | модель знала каждый токен заранее |
| 12,8 | Гамлет, глазами GPT-2 |
| 50 257 | все токены словаря GPT-2 кажутся ей одинаково вероятными, она гадает вслепую |

Бывает и хуже слепого гадания, если модель уверенно ставит не на то.

## Когда сравнивать нельзя

- **У моделей разные словари.** Одна режет слово на три токена, другая берёт его целиком. Первая усредняет по кусочкам, вторая по целым словам, и такие средние сравнивать нельзя.
- **Тексты разные.** Сводка погоды предсказуемее стихов, какую модель ни возьми.
- **Вас интересует качество ответов.** Авторы трансформера применили [сглаживание меток](/blog/2026/transformers-from-scratch-03-training/#4-the-loss-smoothed), то есть отучали модель от полной уверенности в одном слове. Перплексия от этого стала хуже, а переводы лучше. Модель может отлично угадывать слова и при этом говорить неправду.

## Откуда она взялась

Её придумали в 1977 году в IBM, где Фредерик Елинек с коллегами учили машины распознавать речь. Им нужно было число, которое скажет, насколько трудна сама задача. Словарь на тысячу слов бывает лёгким, если следующее слово почти всегда очевидно.
