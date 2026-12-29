---
layout: term
permalink: /ru/glossary/byte-pair-encoding/
term: byte-pair-encoding
title: BPE
aka: Byte-pair encoding, кодирование пар байтов
seo_title: Как работает BPE, токенизация по шагам
seo_description: "Как алгоритм BPE собирает словарь языковой модели. Слияние пар по шагам, код на Python, сравнение с WordPiece и Unigram и цена русского текста в токенах."
answer: BPE составляет словарь, по которому языковая модель режет текст на кусочки, их называют токенами. Алгоритм начинает с отдельных букв, раз за разом сливает самую частую пару соседей и останавливается, когда словарь вырос до нужного размера.
play:
  words: [[понимание, 5], [недопонимание, 3], [понимать, 4]]
  merges: 10
  next: Самая частая пара
  done: Остались пары, которые встретились по три раза. Здесь и остановимся.
  made: Словарь пополнили
  step: Слить пару
  restart: Сначала
  note: Три слова записаны по буквам, а число слева говорит, сколько раз слово встретилось. Нажимайте на кнопку и смотрите, как из букв собирается общая основа. О корнях и суффиксах алгоритму никто не рассказывал, он только считает пары.
lessons:
  - url: /blog/2026/transformers-from-scratch-01-tokenization/
    why: "BPE, написанный с нуля и обученный на полумиллионе пар предложений"
sources:
  - "Gage, P. (1994). A new algorithm for data compression. *The C Users Journal*, 12(2), 23–38."
  - "Sennrich, R., Haddow, B., & Birch, A. (2016). [Neural machine translation of rare words with subword units](https://arxiv.org/abs/1508.07909). ACL."
  - "Kudo, T. (2018). [Subword regularization: improving neural network translation models with multiple subword candidates](https://arxiv.org/abs/1804.10959). ACL."
  - "Petrov, A., La Malfa, E., Torr, P., & Bibi, A. (2023). [Language model tokenizers introduce unfairness between languages](https://arxiv.org/abs/2305.15425). NeurIPS."
near: [rope, perplexity]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-byte-pair-encoding.png
og_image_alt: Как работает BPE, токенизация по шагам
last_modified_at: 2026-12-29
---

{% include glossary/byte-pair-encoding.liquid %}

## Как строится словарь

1. Записать каждое слово по буквам. Знак `▁` отмечает его начало.
2. Посчитать, как часто каждая пара символов стоит рядом. Слово, которое встретилось пять раз, даёт пять голосов.
3. Слить самую частую пару в один символ везде, где она есть, и занести его в словарь.
4. Повторять, пока словарь не наберёт нужный размер. У GPT-2 в нём 50 257 токенов, у GPT-4o около двухсот тысяч.

## На Python

```python
from collections import Counter

words = {"▁понимание": 5, "▁недопонимание": 3, "▁понимать": 4}
words = {tuple(word): count for word, count in words.items()}


def merge(word, pair):
    pieces = []
    for piece in word:
        if pieces and (pieces[-1], piece) == pair:
            pieces[-1] += piece
        else:
            pieces.append(piece)
    return tuple(pieces)


for step in range(10):
    pairs = Counter()
    for word, count in words.items():
        for pair in zip(word, word[1:]):
            pairs[pair] += count
    best = max(pairs, key=lambda pair: (pairs[pair], pair))
    words = {merge(word, best): count for word, count in words.items()}

for word in words:
    print(*word)
```

<pre class="gl-out" markdown="0"><code>▁понимание
▁ н е д о понима ние
▁понимать</code></pre>

Знак ▁ стоит на месте пробела перед словом. После десяти слияний два частых слова собрались целиком, а редкое «недопонимание» пока состоит из кусочков.

## Как режется новое слово

Считать уже ничего не надо. Слово записывают по буквам и повторяют выученные слияния в том порядке, в каком они были найдены. Поэтому любое незнакомое слово распадётся на знакомые куски, в худшем случае на отдельные буквы.

GPT-2 и многие модели после неё начинают с байтов. Байт бывает всего 256 видов, и из байтов в компьютере записан любой символ, поэтому разрезать удаётся любую строку, хоть с эмодзи.

## Во что обходится русский язык

Возьмём фразу *The researcher said she was exhausted* и её перевод *Исследовательница сказала, что вымоталась*. Вот сколько в них токенов.

| Модель | Словарь | По-английски | По-русски |
|---|---|---|---|
| GPT-2 | 50 257 | 7 | 46 |
| GPT-4 | 100 263 | 7 | 19 |
| Llama 3 | 128 256 | 7 | 14 |
| DeepSeek-V3 | 128 815 | 7 | 14 |
| GPT-4o | 200 000 | 7 | 11 |

Словари росли, в них находилось место русским слогам, и та же фраза занимает теперь вчетверо меньше токенов. Работа модели оплачивается по их числу, поэтому и стоит она вчетверо меньше.

## BPE, WordPiece и Unigram

WordPiece и Unigram — это два других способа составить словарь.

| | BPE | WordPiece | Unigram |
|---|---|---|---|
| Начинает | с букв или байтов | с букв | с большого словаря, из которого убирает лишнее |
| Выбирает | самую частую пару | пару, части которой редко встречаются друг без друга | кусочек, который легче всего убрать из словаря |
| Где работает | GPT, Llama 3, DeepSeek-V3 | BERT | T5 |
