---
layout: term
permalink: /ru/glossary/wordpiece/
term: wordpiece
title: "WordPiece"
aka: "Токенизация WordPiece, токенизатор BERT"
seo_title: "WordPiece, что значит ## и как BERT режет слова"
seo_description: "Как WordPiece режет слова на кусочки, что значит знак ##, почему целое слово может превратиться в [UNK] и чем WordPiece отличается от BPE. Код на Python."
answer: "WordPiece — это способ резать слова на кусочки для языковой модели. Его придумали в Google, и им пользуется BERT, модель Google 2018 года, которая разбирает готовый текст, например находит в нём имена. Частое слово остаётся целым, редкое распадается на несколько кусочков, и каждый кусочек, который продолжает слово, помечен знаком ##."
draw:
  label: "Три слова, разрезанные токенизатором BERT. Strawberry превращается в straw и ##berry, unbothered в un, ##bot и ##hered, neuroscience в ne, ##uro и ##science."
  cells:
    - { name: "strawberry", cells: ["+straw", "-##berry"] }
    - { name: "unbothered", cells: ["+un", "-##bot", "-##hered"] }
    - { name: "neuroscience", cells: ["+ne", "-##uro", "-##science"] }
  note: "Три английских слова в том виде, в каком их получает BERT. Закрашенный кусочек начинает слово. Знак ## у остальных значит, что кусочек продолжает слово и приклеивается к предыдущему."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "Что получает BERT и как он на этом учится"
  - url: /blog/2026/transformers-from-scratch-01-tokenization/
    why: "Как шаг за шагом собирают словарь из кусочков"
sources:
  - "Schuster, M., & Nakajima, K. (2012). [Japanese and Korean voice search](https://research.google/pubs/japanese-and-korean-voice-search/). ICASSP, 5149–5152."
  - "Wu, Y., Schuster, M., Chen, Z., et al. (2016). [Google’s neural machine translation system: bridging the gap between human and machine translation](https://arxiv.org/abs/1609.08144). arXiv."
  - "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). NAACL."
  - "Song, X., Salcianu, A., Song, Y., Dopson, D., & Zhou, D. (2021). [Fast WordPiece tokenization](https://arxiv.org/abs/2012.15524). EMNLP."
  - "Hugging Face. [WordPiece tokenization](https://huggingface.co/learn/llm-course/chapter6/6). LLM course."
near: [byte-pair-encoding, token, special-tokens, bert]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-wordpiece.png
og_image_alt: "WordPiece, что значит ## и как BERT режет слова"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Что значит знак \#\#

У модели есть словарь, список всех кусочков, которые она знает. У каждого кусочка свой номер, и вместо текста модель получает эти номера. Ещё ей нужно знать, где кончается одно слово и начинается другое.

WordPiece записывает это в сам кусочек. В словаре BERT `science` — это отдельное слово под номером 2598, а `##science` — конец какого-то длинного слова, и номер у него 22274. Для модели это два разных [токена](/glossary/token/), то есть две разные единицы текста. У BERT несколько версий, здесь и дальше мы берём ту, что сохраняет заглавные буквы.

Чтобы получить текст обратно, программа приклеивает каждый кусочек со знаком ## к предыдущему и убирает знак. Таких продолжений в словаре BERT больше пятой части, 6477 из 28 996.

## Как режут слово

Словарь составляют заранее, как именно, рассказано ниже. Когда модель читает текст, он уже не меняется.

Токенизатор, то есть программа, которая режет текст, ищет в словаре самый длинный кусочек, с которого начинается слово. Он отрезает этот кусочек и делает то же самое с остатком. Вот короткая версия такой программы.

```python
from transformers import AutoTokenizer

bert = AutoTokenizer.from_pretrained("bert-base-cased")
vocab = bert.get_vocab()

def wordpiece(word):
    pieces, start = [], 0
    while start < len(word):
        for end in range(len(word), start, -1):  # the longest first
            piece = ("##" if start else "") + word[start:end]
            if piece in vocab:
                break
        else:  # not even one letter was found
            return ["[UNK]"]
        pieces.append(piece)
        start = end
    return pieces

for word in ["strawberry", "unbothered", "neuroscience", "good", "good🙂"]:
    print(*wordpiece(word), wordpiece(word) == bert.tokenize(word))
```

<pre class="gl-out" markdown="0"><code>straw ##berry True
un ##bot ##hered True
ne ##uro ##science True
good True
[UNK] True</code></pre>

В каждой строке стоят кусочки слова, а True значит, что собственный токенизатор BERT дал те же самые. Слова *strawberry* (клубника) в словаре нет, и самое длинное его начало там — `straw`. Остаётся *berry*, и раз это продолжение слова, токенизатор ищет `##berry`.

Самый длинный кусочек не всегда осмысленный. Человек разделил бы *neuroscience* на *neuro* и *science*. Но кусочка `neuro` в словаре нет, поэтому слово начинается с бессмысленного `ne`.

## Почему может пропасть целое слово

В последней строке вывода стоит [UNK], сокращение от *unknown*, «неизвестное». Такого смайлика в словаре BERT нет. Когда WordPiece не находит какую-то часть слова, он заменяет этой меткой всё слово. Слово *good* в словаре есть, но оно пропадает вместе со смайликом.

Это важно для отзывов и сообщений, где смайлик часто ставят сразу после слова. Если добавить перед ним пробел, *good* останется, а в [UNK] превратится только смайлик. Прежде чем обучать модель, посчитайте, сколько таких меток в ваших текстах.

## Как составляют словарь

Сначала в словаре только отдельные буквы, и у букв внутри слова уже стоит знак ##. Потом программа раз за разом соединяет их в пары, и каждый новый кусочек попадает в словарь.

Так же работает [BPE](/glossary/byte-pair-encoding/), способ, которым пользуются GPT и Llama. Различаются они тем, какую пару соединяют первой. BPE берёт ту, что встречается чаще всех. WordPiece тоже считает, сколько раз встретилась пара, а потом делит это число на то, сколько раз встретилась каждая из двух её частей.

$$\text{оценка}(a, b) = \frac{\text{число}(ab)}{\text{число}(a) \cdot \text{число}(b)}$$

Здесь $$a$$ и $$b$$ — два кусочка, которые стоят рядом, $$\text{число}(ab)$$ показывает, сколько раз пара встретилась в текстах, а $$\text{число}(a)$$ и $$\text{число}(b)$$ — сколько раз встретился каждый кусочек. Попробуем на восьми английских словах. Число рядом со словом в коде показывает, сколько раз это слово встретилось.

```python
from collections import Counter

words = {"the": 12, "that": 10, "to": 9, "hat": 8, "he": 7,
         "sit": 5, "queen": 4, "quiz": 3}
single, pairs = Counter(), Counter()
for word, times in words.items():
    pieces = [word[0]] + ["##" + letter for letter in word[1:]]
    for piece in pieces:
        single[piece] += times
    for pair in zip(pieces, pieces[1:]):
        pairs[pair] += times

score = {(a, b): pairs[a, b] / (single[a] * single[b]) for a, b in pairs}
for pair in [("t", "##h"), ("q", "##u")]:
    print(*pair, pairs[pair], round(score[pair], 3))
print("BPE merges", *max(pairs, key=pairs.get))
print("WordPiece merges", *max(score, key=score.get))
```

<pre class="gl-out" markdown="0"><code>t ##h 22 0.032
q ##u 7 0.143
BPE merges t ##h
WordPiece merges q ##u</code></pre>

После пары стоят два числа, сколько раз она встретилась и её оценка. Пара *t* и *h* встретилась 22 раза, и BPE соединяет её первой.

Пара *q* и *u* встретилась всего семь раз, зато эти две буквы здесь всегда стоят вместе. Её оценка равна 7 / (7 · 7) = 0,143. С буквы *t* слово начинается 31 раз, и девять раз после неё идёт *o*. Поэтому оценка пары *t* и *h* ниже, 22 / (31 · 22) = 0,032, и WordPiece начинает с *q* и *u*.

Точный способ неизвестен. Google описала идею в статьях, но программу, которая собирала словарь BERT, не опубликовала. Формулу выше восстановили по этим статьям другие авторы. Её приводит, например, бесплатный курс Hugging Face, компании, которая публикует модели и программы для работы с ними.

## WordPiece и BPE

| | WordPiece | BPE |
|---|---|---|
| Какую пару соединяют | с самой высокой оценкой | самую частую |
| Как режут новое слово | раз за разом берут самый длинный кусочек из словаря | соединяют пары в том же порядке, в каком их соединяли при составлении словаря |
| Что помечают | продолжение слова, знаком ## | в GPT-2 пробел перед словом |
| Символ, которого нет в словаре | всё слово становится [UNK] | в GPT-2 он распадается на байты, мелкие единицы, в которых его хранит компьютер, а они в словаре есть все |
| Кто пользуется | BERT, DistilBERT, ELECTRA | GPT, Llama 3, Qwen |

## Заглавные буквы и ударения

У BERT есть две основные версии. Та, что называется *uncased*, перед разрезанием делает все буквы строчными и убирает значки ударения, а *cased* оставляет всё как есть. В [уроке о BERT](/blog/2026/transformer-architectures-01-bert/) версия uncased превратила конец фамилии *Gordillo-Pagès* в английское слово *pages*, «страницы». Если вы ищете в тексте имена, берите cased.

## Откуда он взялся

Майк Шустер и Кайсукэ Накадзима придумали WordPiece в Google для голосового поиска на японском и корейском. По-японски пишут без пробелов между словами, и готового способа разделить текст на слова не было. В 2016 году WordPiece пришёл в переводчик Google, а в 2018-м в BERT.

Позже исследователи Google научились резать слово, прочитав его один раз от начала до конца, без возвратов и попыток с кусочками покороче. На обычных текстах их программа работала в среднем в восемь раз быстрее, чем популярная программа Hugging Face.
