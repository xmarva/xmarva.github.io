---
layout: term
permalink: /ru/glossary/wordpiece/
term: wordpiece
title: "WordPiece"
aka: "Токенизация WordPiece, токенизатор BERT"
seo_title: "WordPiece, что значит ## и как BERT режет слова"
seo_description: "Как WordPiece режет слова на кусочки, что значит знак ##, почему целое слово может превратиться в [UNK] и чем WordPiece отличается от BPE. Код на Python."
answer: "WordPiece — это способ резать слова на кусочки для языковой модели BERT и её родни. Частое слово остаётся целым, а редкое распадается, и strawberry («клубника») превращается в straw и ##berry. Знак ## говорит, что кусочек продолжает слово. Если какой-то части нет в словаре, всё слово заменяют меткой [UNK], «неизвестное»."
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
last_modified_at: 2026-12-30
---

{% include glossary/still.liquid %}

## Что значит знак \#\#

[BERT](/glossary/bert/), модель Google 2018 года, разбирает готовый текст, например находит в нём имена. Вместо слов она получает номера. В её словаре, списке всех известных ей кусочков, у каждого номер свой, но по нему не понять, где кончается одно слово и начинается другое.

Поэтому WordPiece ставит пометку в сам кусочек. В словаре BERT `science` — это отдельное слово под номером 2598, а `##science` — хвост какого-то длинного слова, и номер у него 22274. Для модели это два разных [токена](/glossary/token/), то есть две разные единицы текста. Таких продолжений в словаре больше пятой части, 6477 из 28 996. (У BERT несколько версий, здесь и дальше мы берём ту, что сохраняет заглавные буквы.)

По тем же знакам текст собирают обратно. Программа приклеивает каждый кусочек со знаком ## к предыдущему и убирает знак.

## Как режут слово

Словарь составляют заранее, и когда модель читает текст, он уже не меняется. Токенизатор, программа, которая режет текст, ищет в нём самый длинный кусочек, с которого начинается слово, отрезает его и делает то же самое с остатком. Вот короткая версия такой программы.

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

В каждой строке стоят кусочки слова, а True значит, что собственный токенизатор BERT дал те же самые. Слова *strawberry* в словаре нет, и самое длинное его начало там — `straw`. Остаётся *berry*, и раз это продолжение слова, токенизатор ищет `##berry`.

За смыслом он при этом не следит. Человек разделил бы *neuroscience* на *neuro* и *science*. Но кусочка `neuro` в словаре нет, поэтому слово начинается с бессмысленного `ne`.

## Почему может пропасть целое слово

В последней строке вывода от слова *good* со смайликом осталось только [UNK], сокращение от *unknown*. Смайлика в словаре BERT нет, а когда WordPiece не находит какую-то часть слова, он заменяет меткой всё слово. Так что *good*, которое в словаре есть, пропало за компанию.

Осторожнее с отзывами и сообщениями, где смайлик часто ставят сразу после слова. Добавьте перед ним пробел, и *good* останется, а в [UNK] превратится только смайлик. Прежде чем обучать модель, посчитайте, сколько таких меток в ваших текстах.

## Как составляют словарь

Сначала в словаре только отдельные буквы, и у букв внутри слова уже стоит знак ##. Потом программа раз за разом соединяет соседей в пары, и каждый новый кусочек попадает в словарь.

Так же работает [BPE](/glossary/byte-pair-encoding/), способ, которым пользуются GPT и Llama. Расходятся они в том, какую пару соединить первой. BPE берёт ту, что встречается чаще всех. WordPiece ищет пару, части которой держатся друг за друга, как *q* и *u* в английском. Обозначим части пары $$a$$ и $$b$$. WordPiece считает, сколько раз встретилась каждая из них, перемножает эти два числа и делит на результат число встреч самой пары.

$$\text{оценка}(a, b) = \frac{\text{число}(ab)}{\text{число}(a) \cdot \text{число}(b)}$$

Пусть $$a$$ — это *q*, а $$b$$ — это *u*. Тогда $$\text{число}(ab)$$ показывает, сколько раз они встретились парой, а $$\text{число}(a)$$ и $$\text{число}(b)$$ говорят, сколько раз встретилась каждая из букв вообще. Проверим на восьми английских словах. Число рядом со словом в коде показывает, сколько раз оно попалось.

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

После пары стоят два числа, сколько раз она встретилась и её оценка. Пара *t* и *h* встретилась 22 раза, и BPE соединяет её первой (*merges* значит «соединяет»).

Пара *q* и *u* попалась всего семь раз, но порознь эти буквы здесь не ходят, и её оценка равна 7 / (7 · 7) = 0,143. А с буквы *t* слово начинается 31 раз, и девять раз после неё идёт *o*. Поэтому оценка пары *t* и *h* ниже, 22 / (31 · 22) = 0,032, и WordPiece начинает с *q* и *u*.

Точный способ, впрочем, неизвестен. Google описала идею в статьях, но программу, которая собирала словарь BERT, не опубликовала. Формулу выше восстановили по этим статьям другие авторы. Её приводит, например, бесплатный курс Hugging Face, компании, которая публикует модели и программы для работы с ними.

## Чем WordPiece отличается от BPE

| | WordPiece | BPE |
|---|---|---|
| Какую пару соединяют | с самой высокой оценкой | самую частую |
| Как режут новое слово | раз за разом берут самый длинный кусочек из словаря | соединяют пары в том же порядке, в каком их соединяли при составлении словаря |
| Что помечают | продолжение слова, знаком ## | в GPT-2 пробел перед словом |
| Символ, которого нет в словаре | всё слово становится [UNK] | в GPT-2 он распадается на байты, мелкие единицы, в которых его хранит компьютер, а они в словаре есть все |
| Кто пользуется | BERT, DistilBERT, ELECTRA | GPT, Llama 3, Qwen |

## Заглавные буквы и ударения

Ещё до разрезания текст могут упростить. У BERT есть две основные версии, и та, что называется *uncased*, сначала делает все буквы строчными и убирает значки ударения, а *cased* оставляет всё как есть. Именам такая уборка вредит. В [уроке о BERT](/blog/2026/transformer-architectures-01-bert/) версия uncased превратила конец фамилии *Gordillo-Pagès* в английское слово *pages*, «страницы». Если вы ищете в тексте имена, берите cased.

## Кто придумал WordPiece

По-японски пишут без пробелов между словами, и готового способа разделить такой текст на слова не было. А в Google как раз делали голосовой поиск на японском и корейском, и для него Майк Шустер и Кайсукэ Накадзима придумали WordPiece. В 2016 году он пришёл в переводчик Google, а в 2018-м в BERT.

Позже исследователи Google научились резать слово, прочитав его один раз от начала до конца, без возвратов и попыток с кусочками покороче. На обычных текстах их программа работала в среднем в восемь раз быстрее, чем популярная программа Hugging Face.
