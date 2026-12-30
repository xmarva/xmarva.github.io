---
layout: term
permalink: /ru/glossary/bert/
term: bert
title: "BERT"
aka: "Bidirectional Encoder Representations from Transformers"
seo_title: "BERT, модель, которая училась вставлять пропущенные слова"
seo_description: "Как BERT выучила язык, угадывая скрытые слова, что она понимает и где ошибается, чем отличается от GPT и для чего её используют. С примерами."
answer: "BERT — это языковая модель, которую Google опубликовала в 2018 году. Она читает текст целиком и даёт каждому слову список чисел, который зависит от слов вокруг. Этому она научилась, угадывая скрытые слова в книгах и в Википедии. Сама BERT текстов не пишет. С её помощью ищут документы, раскладывают тексты по темам и находят в них имена, даты и другие подробности."
draw:
  label: "Догадки BERT о скрытом слове в предложении «You cut bread with a ...». Knife 72 %, stick 8 %, fork 4 %."
  rows:
    - { name: "knife (нож)", width: 72, text: "72 %" }
    - { name: "stick (палка)", width: 8, text: "8 %", rest: true }
    - { name: "fork (вилка)", width: 4, text: "4 %", rest: true }
  note: "В предложении <em>You cut bread with a ___</em>, «Хлеб режут …», скрыто одно слово. Это три лучшие догадки BERT и вероятность, которую она даёт каждой."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "BERT на PyTorch, доученная для настоящей задачи"
  - url: /blog/2026/transformer-architectures-02-modernbert/
    why: "Что изменилось в BERT за шесть лет"
sources:
  - "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). NAACL."
  - "Liu, Y., Ott, M., Goyal, N., et al. (2019). [RoBERTa: a robustly optimized BERT pretraining approach](https://arxiv.org/abs/1907.11692). arXiv."
  - "Nayak, P. (2019). [Understanding searches better than ever before](https://blog.google/products/search/search-language-understanding-bert/). Google blog."
  - "Warner, B., Chaffin, A., Clavié, B., et al. (2024). [Smarter, better, faster, longer: a modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference](https://arxiv.org/abs/2412.13663). arXiv."
near: [encoder, gpt, special-tokens, fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-bert.png
og_image_alt: "BERT, модель, которая училась вставлять пропущенные слова"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Как её учили

Возьмём текст, скроем часть слов и попросим модель их восстановить. Для такого упражнения никому не нужно готовить ответы, они есть в самом тексте. Поэтому модель может учиться на миллиардах слов.

BERT работает с [токенами](/glossary/token/), то есть словами и кусочками слов. В каждом тексте для угадывания выбирают 15 % токенов. Большую часть из них, 80 %, заменяют меткой `[MASK]`. Ещё 10 % заменяют случайным токеном, а последние 10 % оставляют как есть. Так модель учится проверять и те слова, которые видит, и ждёт вопроса не только там, где стоит `[MASK]`.

```python
import random
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
text = ("The library closes at six, so Maria took the books home "
        "and read the longest one until midnight.")
tokens = tokenizer.tokenize(text)
random.seed(4)

shown, asked = [], []
for token in tokens:
    if random.random() < 0.15:  # this token has to be guessed
        asked.append(token)
        chance = random.random()
        if chance < 0.8:
            token = "[MASK]"
        elif chance < 0.9:
            token = random.choice(tokenizer.convert_ids_to_tokens(range(1000, 28996)))
    shown.append(token)
print(tokenizer.convert_tokens_to_string(shown))
print("to guess:", asked)
```

<pre class="gl-out gl-told" markdown="0"><code>The [MASK] closes [MASK] six, so Maria took the books [MASK] and read the longest one until midnight.
to guess: ['library', 'at', 'home']</code></pre>

Программа готовит одно такое упражнение по предложению «Библиотека закрывается в шесть, поэтому Мария взяла книги домой и до полуночи читала самую длинную». Здесь все три выбранных слова превратились в `[MASK]`. Во второй строке, *to guess*, стоят ответы, которые нужно угадать. Чтобы угадать *library*, «библиотека», нужно читать дальше, подсказки *closes*, «закрывается», и *books*, «книги», стоят позже. А чтобы угадать *home*, «домой», нужны слова перед ним. Поэтому BERT учитывает слова с обеих сторон. Первая буква в её названии — это *bidirectional*, «двунаправленная».

Было и второе упражнение. Модели давали два предложения и спрашивали, шло ли второе за первым в настоящем тексте. В 2019 году авторы RoBERTa, улучшенной версии BERT, показали, что без него результаты такие же или чуть лучше.

## Что она понимает

В нашем [уроке о BERT](/blog/2026/transformer-architectures-01-bert/) мы дали ей предложения с одним скрытым словом. Вот её первая догадка для каждого и вероятность, которую она ей даёт.

| Предложение | Догадка BERT |
|---|---|
| The capital of Portugal is ___. (Столица Португалии — …) | Lisbon, «Лиссабон», 73 % |
| The keys to the old cabinet ___ on the kitchen table. (Ключи от старого шкафа … на кухонном столе) | were, «были», 52 % |
| The key to the old cabinets ___ on the kitchen table. (Ключ от старых шкафов … на кухонном столе) | was, «был», 41 % |
| Birds can ___. (Птицы умеют …) | fly, «летать», 19 % |
| Birds cannot ___. (Птицы не умеют …) | fly, «летать», 37 % |

Столицу Португалии она знает. Для «ключей» она выбирает «были», а для «ключа» — «был», хотя ближе стоит другое существительное. А вот слово «не» почти не замечает. Когда в предложении сказано, что птицы чего-то не умеют, она отвечает «летать» даже увереннее, 37 % против 19 %.

## BERT и GPT

Модели, которые читают текст и описывают его числами, называют энкодерами, а те, что пишут, — декодерами. GPT, на которой построен ChatGPT, — это декодер.

| | BERT | [GPT](/glossary/gpt/) |
|---|---|---|
| Что видит | слова слева и справа | только слова слева |
| Как училась | восстанавливала скрытые слова | угадывала следующее слово |
| Что выдаёт | список чисел для каждого слова | текст |
| Вид модели | [энкодер](/glossary/encoder/) | [декодер](/glossary/decoder/) |

BERT выпустили в двух размерах, со 110 и 340 миллионами весов, то есть выученных чисел. По нынешним меркам это мало, и она работает на обычном компьютере.

## Для чего её используют

Чтобы BERT справлялась с конкретной задачей, её немного доучивают на примерах этой задачи. Это называется [дообучением](/glossary/fine-tuning/). В нашем уроке она так научилась находить персональные данные в финансовых документах.

В 2018 году она набрала в среднем 80,5 % на GLUE, наборе проверок на понимание текста, на 7,7 процентного пункта больше, чем лучшая модель до неё. В октябре 2019 года Google написала, что BERT помогает поиску понимать каждый десятый запрос на английском в США.

Есть у неё и неудобное ограничение. BERT читает не больше 512 токенов, поэтому длинный документ приходится резать на части. ModernBERT, более новая модель того же вида, читает 8192.
