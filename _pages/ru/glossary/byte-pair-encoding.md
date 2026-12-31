---
layout: term
permalink: /ru/glossary/byte-pair-encoding/
term: byte-pair-encoding
title: BPE
aka: Byte-pair encoding, кодирование пар байтов
seo_title: Как работает BPE, токенизация по шагам
seo_description: "Как алгоритм BPE собирает словарь языковой модели. Слияние пар по шагам, код на Python, сравнение с WordPiece и Unigram и цена русского текста в токенах."
answer: "BPE — это алгоритм, который собирает для языковой модели словарь токенов, кусочков, на которые она режет текст. Он начинает с отдельных букв, раз за разом сливает самую частую пару соседей и останавливается, когда словарь вырос до нужного размера. Частые слова попадают туда целиком, а редкие складываются из частей."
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
last_modified_at: 2026-12-30
---

{% include glossary/byte-pair-encoding.liquid %}

## Как строится словарь

В словах *понимание*, *недопонимание* и *понимать* человек сразу видит общую основу, а BPE доходит до неё счётом.

1. Взять тексты, на которых строят словарь, и записать каждое слово по буквам. Знак `▁` отмечает его начало.
2. Посчитать, как часто каждая пара символов стоит рядом. Слово, которое встретилось пять раз, даёт пять голосов.
3. Слить самую частую пару в один символ везде, где она есть, и занести его в словарь.
4. Повторять, пока словарь не наберёт нужный размер. У GPT-2 в нём 50 257 [токенов](/glossary/token/), у GPT-4o около двухсот тысяч.

## BPE на Python

Возьмём те же слова и сделаем десять слияний.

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

Два частых слова собрались целиком. Редкое *недопонимание* пока состоит из кусочков, и один из них, *понима*, — та самая общая основа.

## Как режется новое слово

Считать уже ничего не надо. Слово записывают по буквам и повторяют выученные слияния в том порядке, в каком они были найдены. Поэтому любое незнакомое слово распадётся на знакомые куски, в худшем случае на отдельные буквы.

Незнакомой бывает и сама буква, и на этот случай GPT-2 и многие модели после неё начинают с байтов. Из них в компьютере записан любой символ, а разных байтов всего 256, поэтому разрезать удаётся любую строку, хоть с эмодзи.

## Во что обходится русский язык

Пары считают по текстам, и если на каком-то языке текстов мало, его слова остаются мелко нарезанными. Вот сколько токенов во фразе *The researcher said she was exhausted* и в её переводе *Исследовательница сказала, что вымоталась*.

| Модель | Словарь | По-английски | По-русски |
|---|---|---|---|
| GPT-2 | 50 257 | 7 | 46 |
| GPT-4 | 100 263 | 7 | 19 |
| Llama 3 | 128 256 | 7 | 14 |
| DeepSeek-V3 | 128 815 | 7 | 14 |
| GPT-4o | 200 000 | 7 | 11 |

Словари росли, в них находилось место русским слогам, и та же фраза занимает теперь вчетверо меньше токенов. Платят за работу модели по их числу, и при одинаковой цене токена счёт уменьшается во столько же раз.

## BPE, WordPiece и Unigram

Словарь собирают и по-другому. [WordPiece](/glossary/wordpiece/) иначе выбирает пару, а Unigram идёт с обратного конца, от большого словаря к маленькому.

| | BPE | WordPiece | Unigram |
|---|---|---|---|
| Начинает | с букв или байтов | с букв | с большого словаря, из которого убирает лишнее |
| Выбирает | самую частую пару | пару, части которой редко встречаются друг без друга | кусочек, который легче всего убрать из словаря |
| Где работает | GPT, Llama 3, DeepSeek-V3 | BERT | T5 |
