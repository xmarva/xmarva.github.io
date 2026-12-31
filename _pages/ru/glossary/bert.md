---
layout: term
permalink: /ru/glossary/bert/
term: bert
title: "BERT"
aka: "Bidirectional Encoder Representations from Transformers"
seo_title: "BERT, модель, которая училась вставлять пропущенные слова"
seo_description: "Как BERT выучила язык, угадывая скрытые слова, что она понимает и где ошибается, чем отличается от GPT и для чего её используют. С примерами."
answer: "BERT — это языковая модель Google, которая читает тексты, но сама их не пишет. Она вышла в 2018 году и выучила язык, угадывая скрытые слова в книгах и в Википедии. Каждому слову она даёт список чисел, который зависит от слов вокруг. По этим числам ищут документы, раскладывают тексты по темам и находят в них имена и даты."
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
last_modified_at: 2026-12-30
---

{% include glossary/art/ru/bert.liquid %}

## Как BERT учили

Закройте в тексте несколько слов и попросите модель их восстановить. Ответы готовить никому не нужно, они есть в самом тексте, поэтому учиться можно на миллиардах слов. Такое упражнение называется [обучением на скрытых словах](/glossary/masked-language-modelling/).

BERT работает с [токенами](/glossary/token/), то есть словами и кусочками слов, и для угадывания в каждом тексте выбирают 15 % из них. С выбранными поступают по-разному: 80 % заменяют меткой `[MASK]`, ещё 10 % случайным токеном, а последние 10 % оставляют как есть. Если бы закрывали меткой все, модель ждала бы вопроса только там, где стоит `[MASK]`. А так она учится проверять и те слова, которые видит.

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

Это одно такое упражнение по предложению «Библиотека закрывается в шесть, поэтому Мария взяла книги домой и до полуночи читала самую длинную». Все три выбранных слова здесь превратились в `[MASK]`, а во второй строке (*to guess*) стоят ответы.

Чтобы угадать *library*, «библиотека», нужно читать дальше, подсказки *closes*, «закрывается», и *books*, «книги», стоят позже. А *home*, «домой», подсказывают слова перед ним. Поэтому BERT смотрит в обе стороны, и первая буква в её названии — это *bidirectional*, «двунаправленная».

Было и второе упражнение. Модели давали два предложения и спрашивали, шло ли второе за первым в настоящем тексте. В 2019 году авторы RoBERTa, улучшенной версии BERT, его убрали, и результаты остались такими же или стали чуть лучше.

## Что BERT знает и где ошибается

В нашем [уроке о BERT](/blog/2026/transformer-architectures-01-bert/) мы дали ей предложения с одним скрытым словом. Вот её первые догадки и вероятность, которую она даёт каждой.

| Предложение | Догадка BERT |
|---|---|
| The capital of Portugal is ___. (Столица Португалии — …) | Lisbon, «Лиссабон», 73 % |
| The keys to the old cabinet ___ on the kitchen table. (Ключи от старого шкафа … на кухонном столе) | were, «были», 52 % |
| The key to the old cabinets ___ on the kitchen table. (Ключ от старых шкафов … на кухонном столе) | was, «был», 41 % |
| Birds can ___. (Птицы умеют …) | fly, «летать», 19 % |
| Birds cannot ___. (Птицы не умеют …) | fly, «летать», 37 % |

Столицу Португалии она знает. С грамматикой тоже справляется, для «ключей» выбирает «были», а для «ключа» — «был», хотя ближе стоит другое существительное. А вот слово «не» почти не замечает. На вопрос, чего птицы не умеют, она отвечает «летать», причём увереннее, чем на вопрос, что они умеют, 37 % против 19 %.

## Чем BERT отличается от GPT

Модели, которые читают текст и описывают его числами, называют энкодерами, а те, что пишут, — декодерами. BERT из первых, GPT, на которой построен ChatGPT, из вторых.

| | BERT | [GPT](/glossary/gpt/) |
|---|---|---|
| Что видит | слова слева и справа | только слова слева |
| Как училась | восстанавливала скрытые слова | угадывала следующее слово |
| Что выдаёт | список чисел для каждого слова | текст |
| Вид модели | [энкодер](/glossary/encoder/) | [декодер](/glossary/decoder/) |

## Для чего используют BERT

Сразу после обучения BERT умеет только вставлять пропущенные слова, а такая работа мало кому нужна. Поэтому модель немного доучивают на примерах конкретной задачи, это называется [дообучением](/glossary/fine-tuning/). В нашем уроке она так научилась находить персональные данные в финансовых документах.

В 2018 году BERT набрала в среднем 80,5 % на GLUE, наборе проверок на понимание текста, на 7,7 процентного пункта больше, чем лучшая модель до неё. В октябре 2019 года Google написала, что BERT помогает поиску понимать каждый десятый запрос на английском в США.

BERT выпустили в двух размерах, со 110 и 340 миллионами весов, то есть выученных чисел. По нынешним меркам это мало, ей хватает обычного компьютера. Неудобно другое: за раз она читает не больше 512 токенов, и длинный документ нужно резать на части. ModernBERT, более новая модель того же вида, читает 8192.
