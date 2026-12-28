---
layout: post
lang: ru
permalink: /ru/blog/2025/tokenization/
title: "Пишем токенизатор BPE на Python"
date: 2025-02-14 15:00:00
last_updated: 2026-10-31
description: "Шаг за шагом пишем BPE на Python, обучаем его на английских и русских предложениях из Tatoeba и сравниваем с готовым токенизатором Hugging Face"
tags: [tokenization, bpe, algorithms, nlp]
categories: machine-learning
featured: false
og_image: https://modelsofmind.com/assets/posts/tfs/01/ru/cover.png
---
{% raw %}

*Токенизатор из этой статьи я писала для первой версии курса о трансформерах. Нынешний курс проходит ту же дорогу с самого начала, каждое число в нём проверено, а токенизаторы GPT-4o и Llama 3 разобраны по винтикам: [Токенизация и BPE с нуля](/blog/2026/transformers-from-scratch-01-tokenization/).*

## Зачем резать текст на кусочки
{: id="tokenization"}

[![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=plastic&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/qmarva/1-bpe-tokenization-algorithm-eng?scriptVersionId=231677033) [![Colab](https://img.shields.io/badge/Colab-F9AB00?style=plastic&logo=google-colab&logoColor=white)](https://colab.research.google.com/drive/1lmfuMdC8v-lXL_MuyC0uBewdLLCTQzCO?usp=sharing)

Почти любая работа с языком начинается с ножниц. Прежде чем модель возьмётся за текст, его нужно разрезать на осмысленные кусочки, *токены*.

Кусочком может быть слово, часть слова или даже отдельная буква. Когда-то обходились простыми средствами: резали текст по пробелам, слова и знаки препинания вылавливали регулярными выражениями, а для сокращений писали правила вручную. На языках с богатой морфологией, скажем на русском или финском, и на сложных сочетаниях слов такие приёмы буксовали.

Да и на самом обычном тексте они часто подводят: теряются от опечаток, от редких слов, от нескольких языков сразу. Какое-нибудь «хорошоооо» или предложение, где перемешаны два языка, способно сломать классический токенизатор.

Сегодня почти всюду текст режут на *подслова*, и самый известный из таких алгоритмов — [BPE (byte-pair encoding, попарное слияние байтов)](https://arxiv.org/pdf/1508.07909). Он ищет равновесие: токены должны остаться осмысленными, а место в словаре не должно тратиться зря. Мы напишем BPE сами, разберём его во всех подробностях, а потом научимся работать с готовыми токенизаторами из библиотеки Hugging Face.

Импортируем всё, что понадобится по дороге:

```python
import re
import spacy
import numpy as np
import pandas as pd
from datasets import load_dataset

from dataclasses import dataclass
from tqdm.notebook import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from itertools import chain
from typing import List, Dict, Tuple
from collections import Counter, defaultdict
```

---

## Предложения из Tatoeba
{: id="loading-data"}

Учиться токенизатор будет на Tatoeba, параллельном корпусе, где у каждого английского предложения есть русский перевод. Загрузим его библиотекой [Hugging Face Datasets](http://huggingface.co/docs/datasets/loading). Из предложений того же собрания [Артече и Швенк (2019)](https://arxiv.org/abs/1812.10464) составили тест для многоязычных моделей.

[Tatoeba](https://tatoeba.org/en/sentences/index) собирает предложения с переводами для тех, кто учит языки, раздаёт их бесплатно и охватывает уже больше 400 языков. Название взято из японского: «татоэба» (例えば) значит «например». Пишут и правят собрание добровольцы, все вместе и у всех на виду, а себя они называют татоэбанцами.

Нам понадобятся только английская и русская части. Предложения там короткие и житейские, вроде «Let's try something.» и его перевода «Давайте что-нибудь попробуем!».

Трансформерам это на руку: они работают с последовательностями ограниченной длины. В устройство самих трансформеров мы здесь углубляться не станем и займёмся одной только подготовкой текста.

```python
def load_translation_dataset():
    print("Loading Tatoeba en-ru...")
    try:
        dataset = load_dataset("Helsinki-NLP/tatoeba", lang1="en", lang2="ru", trust_remote_code=True)

    except Exception as e:
        print(f"Error while loading dataset: {e}")
        raise

    print("\nDataset structure:")
    print(dataset)

    print("\nData sample:")
    for i in range(2):
        print(f"EN: {dataset['train'][i]['translation']['en']}")
        print(f"RU: {dataset['train'][i]['translation']['ru']}\n")

    return dataset
    
    dataset = load_translation_dataset()
```

```python
dataset = load_translation_dataset()
```

---

## Что за тексты нам достались
{: id="data-analysis"}

Прежде чем что-нибудь строить, посмотрим, с чем имеем дело. Глубокого анализа не будет, хватит самой простой статистики.

Функция `analyze_dataset` сообщает, что в английском предложении в среднем 7,2 слова, а в русском 6,2. Самые длинные, в 30 и 28 слов, заметно выбиваются из общего ряда, и их, возможно, придётся обрезать.

Обе гистограммы тянут длинный хвост вправо, но большинство предложений короче 15 слов. От таких наблюдений зависит выбор гиперпараметров модели. Скажем, `max_length=64` даёт место с запасом, а предложение покороче просто дополнят до нужной длины.

```python
def analyze_dataset(dataset, n_samples: int = 1000):
    samples = dataset['train'].select(range(n_samples))

    en_lengths = [len(s['translation']['en'].split()) for s in samples]
    ru_lengths = [len(s['translation']['ru'].split()) for s in samples]

    print(f"Analysis based on first {n_samples} samples:")
    print(f"\nEnglish sentences:")
    print(f"Average length: {np.mean(en_lengths):.1f} words")
    print(f"Max length: {max(en_lengths)} words")
    print(f"Min length: {min(en_lengths)} words")

    print(f"\nRussian sentences:")
    print(f"Average length: {np.mean(ru_lengths):.1f} words")
    print(f"Max length: {max(ru_lengths)} words")
    print(f"Min length: {min(ru_lengths)} words")

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    sns.histplot(en_lengths, bins=30)
    plt.title('English Sentence Lengths')
    plt.xlabel('Words')

    plt.subplot(1, 2, 2)
    sns.histplot(ru_lengths, bins=30)
    plt.title('Russian Sentence Lengths')
    plt.xlabel('Words')

    plt.tight_layout()
    plt.show()

    return max(max(en_lengths), max(ru_lengths))
```

```python
max_sentence_length = analyze_dataset(dataset)
```

---

## Сначала токенизатор попроще
{: id="simple-tokenizer"}

Начнём с класса `BaseTokenizer`. Он готовит текст, заводит словарь токенов и считает, как часто каждый из них встречается. На этом фундаменте встанут токенизаторы посложнее, и общее устройство достанется им в наследство.

Класс объявим с декоратором [@dataclass](https://docs.python.org/3/library/dataclasses.html), чтобы конструктор написался сам. Параметров четыре: язык текста (`language`), наибольший размер словаря (`vocab_size`), наименьшая частота, при которой токен попадает в словарь (`min_freq`), и список служебных токенов (`special_tokens`).

Если `special_tokens` не указать, служебных будет четыре: `<PAD>` заполняет пустые места, `<UNK>` заменяет неизвестный символ, а `<BOS>` и `<EOS>` отмечают начало и конец текста.

```python
@dataclass
class BaseTokenizer:
    language: str
    vocab_size: int
    min_freq: int = 2
    special_tokens: List[str] = None
```

Метод `__post_init__` вызывается сразу после создания объекта. В нём мы заводим два словаря Python: `token2id` переводит токен в номер, а `id2token` переводит номер обратно в токен. Служебные токены проходят без очереди, раньше всех остальных, поэтому `<PAD>` получает номер 0, `<UNK>` номер 1 и так далее.

```python
def __post_init__(self):
    self.special_tokens = self.special_tokens or ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
    self.token2id = {token: idx for idx, token in enumerate(self.special_tokens)}
    self.id2token = {idx: token for idx, token in enumerate(self.special_tokens)}
```

Готовит текст метод `preprocess_text`. Он приводит всё к строчным буквам и разбивает на токены регулярным выражением.

Выражение `r"\w+[\w']*|['’][a-z]+|[^\w\s]"` ловит:
- слова, в том числе с апострофом внутри (`don't` → `["don't"]`);
- сокращения, которые с апострофа начинаются (`'s` → `["'s"]`);
- отдельные знаки препинания (`"!"` → `["!"]`).

Всех случаев такое выражение не предусмотрит. Эмодзи и составные символы, например, могут преподнести сюрприз, и под свою задачу его придётся доработать.

```python
def preprocess_text(self, text: str) -> List[str]:
    tokens = re.findall(r"\w+[\w']*|['’][a-z]+|[^\w\s]", text.lower())
    return tokens
```

Метод `get_stats` подсчитывает, сколько раз встретился каждый токен: пропускает тексты из списка `examples` через `preprocess_text` и пополняет счётчик `Counter`.

Для текста `"Hello, world!"` получится счётчик с ключами `["hello", ",", "world", "!"]` и их частотами. По нему можно отбирать токены в словарь, сверяясь с `min_freq` и `vocab_size`. Наш учебный код оба параметра исправно принимает, но самого отбора не делает.

```python
def get_stats(self, examples: List[str]) -> Counter:
    counter = Counter()
    for text in examples:
        tokens = self.preprocess_text(text)
        counter.update(tokens)
    return counter
```

Соберём всё в один класс:

```python
@dataclass
class BaseTokenizer:
    language: str
    vocab_size: int
    min_freq: int = 2
    special_tokens: List[str] = None

    def __post_init__(self):
        self.special_tokens = self.special_tokens or ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
        self.token2id = {token: idx for idx, token in enumerate(self.special_tokens)}
        self.id2token = {idx: token for idx, token in enumerate(self.special_tokens)}

    def preprocess_text(self, text: str) -> List[str]:
        tokens = re.findall(r"\w+[\w']*|['’][a-z]+|[^\w\s]", text.lower())
        return tokens

    def get_stats(self, examples: List[str]) -> Counter:
        counter = Counter()
        for text in examples:
            tokens = self.preprocess_text(text)
            counter.update(tokens)
        return counter
```

```python
en_tokenizer = BaseTokenizer(language='en', vocab_size=32000)
ru_tokenizer = BaseTokenizer(language='ru', vocab_size=32000)
```

Недостатков у такой простоты хватает. Вместе с заглавными буквами может пропасть и то, что они сообщали. О морфологии токенизатор не подозревает вовсе, поэтому с редкими словами и омонимами ему придётся туго.

Напишем функцию `analyze_token_statistics`, которая сосчитает разные токены и покажет самые частые:

```python
def analyze_token_statistics(dataset, tokenizer: BaseTokenizer, n_samples: int = 1000):
    samples = dataset['train'].select(range(n_samples))
    texts = [s['translation'][tokenizer.language] for s in samples]

    stats = tokenizer.get_stats(texts)

    print(f"\nToken statistics for {tokenizer.language}:")
    print(f"Total unique tokens: {len(stats)}")
    print("\nTop 10 most frequent tokens:")
    for token, count in stats.most_common(10):
        print(f"{token}: {count}")

    return stats
```

```python
en_stats = analyze_token_statistics(dataset, en_tokenizer)
ru_stats = analyze_token_statistics(dataset, ru_tokenizer)
```

Разных токенов в английских предложениях 1337, а в русских 2065. Виноват в этом сам язык: у русского богаче морфология, больше приставок и окончаний, а значит, и словоформ. Возглавляют оба списка точка и запятая, так что знаки препинания, видимо, лучше заранее отсеивать или обрабатывать отдельно.

Любопытно, что кавычка `"` чаще попадается в английских предложениях, 146 раз. Скорее всего, такова уж манера переводить, принятая на Tatoeba.

Главная же беда в том, что слова этот токенизатор не делит. Каждое редкое слово занимает в словаре отдельное место, и словарь пухнет. Самое время позвать на помощь BPE.

---

## Как работает BPE
{: id="bpe-tokenization-algorithm"}

Весь **BPE** держится на одной мысли: раз за разом находить самую частую пару соседних символов или токенов и сливать её в один. Так понемногу складывается словарь подслов. Редкое или сложное слово больше не застаёт токенизатор врасплох, он разбирает его на знакомые части.

### Класс BPETokenizer
{: id="bpetokenizer-class"}

Объявим класс, снова с декоратором `@dataclass`. Он наследует от `BaseTokenizer`, поэтому параметры `language`, `vocab_size`, `min_freq` и `special_tokens` достаются ему даром.

```python
@dataclass
class BPETokenizer(BaseTokenizer):
```

### Начальное состояние
{: id="initialization"}

Метод `__post_init__`, как и прежде, вызывается после создания объекта и делает три дела:
1. Вызывает родительский `__post_init__`, чтобы завести общие словари вроде `token2id`.
2. Добавляет словарь `merges`, где будет записано, какая пара символов во что слилась (`('h', 'e')` → `'he'`).
3. Кладёт в `vocab` служебные токены.

```python
def __post_init__(self):
    super().__post_init__()
    self.merges = {}
    self.vocab = set(self.special_tokens)
```

### Пары соседних символов
{: id="generating-character-pairs"}

Метод `get_pairs` раскладывает слово на пары соседних символов. Из `['h', 'e', 'l', 'l', 'o']` он сделает `[('h', 'e'), ('e', 'l'), ('l', 'l'), ('l', 'o')]`. Среди таких пар мы и будем при обучении искать самую частую.

```python
def get_pairs(self, word: List[str]) -> List[Tuple[str, str]]:
    return [(word[i], word[i+1]) for i in range(len(word)-1)]
```

---

## Обучаем токенизатор
{: id="training-the-tokenizer"}

Сердце BPE — метод `train`. Работает он в несколько приёмов.

**Собираем начальную статистику.**
- Разбиваем каждый токен на символы и считаем, как часто встречается каждая такая запись. Токен `"hello"`, например, превращается в `['h', 'e', 'l', 'l', 'o']`, и при каждой встрече с ним счётчик для `'h e l l o'` прибавляет единицу.
- Собираем все разные символы, какие попались в текстах.

```python
word_freqs = defaultdict(int)
all_chars = set()

for text in texts:
    tokens = self.preprocess_text(text)
    for token in tokens:
        chars = list(token)
        word_freqs[' '.join(chars)] += 1
        all_chars.update(chars)
```

**Добавляем символы в словарь.**
- Каждый символ (`'h'`, `'e'` и так далее), которого в `token2id` и `vocab` ещё нет, попадает туда. Теперь номер есть у любого из них, даже если он ни с чем не сольётся.

```python
for char in sorted(all_chars):
    if char not in self.token2id:
        idx = len(self.token2id)
        self.token2id[char] = idx
        self.id2token[idx] = char
        self.vocab.add(char)
```

**Сливаем пары в цикле.**
- На каждом шаге считаем, как часто в нынешней записи слов встречается каждая пара соседних символов. У слова `'h e l l o'`, например, это `('h', 'e')`, `('e', 'l')` и так далее.
- Выбираем самую частую пару (допустим, ею оказалась `('l', 'l')` из слова `hello`) и создаём новый токен `'ll'`.
- Обновляем `merges`, `vocab`, `token2id` и `id2token`.
- Переписываем слова, подставляя вместо пары новый токен, и пересчитываем частоты. После слияния `('l', 'l')` вместо `'h e l l o'` получится `'h e ll o'`.

```python
for step in tqdm(range(num_merges)):
    pair_freqs = defaultdict(int)
    # Count pair frequencies
    for word, freq in word_freqs.items():
        symbols = word.split()
        pairs = self.get_pairs(symbols)
        for pair in pairs:
            pair_freqs[pair] += freq

    if not pair_freqs:
        break  # No pairs left → stop

    best_pair = max(pair_freqs.items(), key=lambda x: x[1])[0]
    new_token = ''.join(best_pair)
    self.merges[best_pair] = new_token
    self.vocab.add(new_token)

    # Update vocabulary
    if new_token not in self.token2id:
        idx = len(self.token2id)
        self.token2id[new_token] = idx
        self.id2token[idx] = new_token

    # Recalculate frequencies with new token
    new_word_freqs = defaultdict(int)
    for word, freq in word_freqs.items():
        symbols = word.split()
        i = 0
        new_symbols = []
        while i < len(symbols):
            if i < len(symbols)-1 and (symbols[i], symbols[i+1]) == best_pair:
                new_symbols.append(new_token)
                i += 2
            else:
                new_symbols.append(symbols[i])
                i += 1
        new_word = ' '.join(new_symbols)
        new_word_freqs[new_word] += freq

    word_freqs = new_word_freqs
```

Если `num_merges` слишком велико и пары кончились раньше срока, обучение останавливается. Следить за тем, как растёт словарь, удобно по полосе прогресса: она отсчитывает слияния.

---

### Разбиваем текст на токены
{: id="text-tokenization"}

Метод `tokenize` превращает текст в номера токенов:
1. Текст разбивается на слова и знаки методом `preprocess_text`.
2. В начало ставится служебный токен `<BOS>`.
3. С каждым словом (возьмём `"hello"`) происходит вот что:
   - Слово раскладывается на символы `['h', 'e', 'l', 'l', 'o']`.
   - К ним одно за другим применяются слияния из `merges`. Если в `merges` есть `('l', 'l')`, список превратится в `['h', 'e', 'll', 'o']`, после чего очередь дойдёт до оставшихся пар.
   - Символы, которых нет в словаре (скажем, `'#'`), заменяются на `<UNK>`.
4. В конец добавляется `<EOS>`.

```python
def tokenize(self, text: str) -> List[int]:
    tokens = self.preprocess_text(text)
    result = [self.token2id['<BOS>']]

    for token in tokens:
        symbols = list(token)

        while len(symbols) > 1:
            pairs = self.get_pairs(symbols)
            # Find first available merge pair
            pair_to_merge = None
            for pair in pairs:
                if pair in self.merges:
                    pair_to_merge = pair
                    break
            if not pair_to_merge:
                break

            # Replace pair with new token
            i = 0
            new_symbols = []
            while i < len(symbols):
                if i < len(symbols)-1 and (symbols[i], symbols[i+1]) == pair_to_merge:
                    new_symbols.append(self.merges[pair_to_merge])
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols

        # Add final symbols to result
        for symbol in symbols:
            if symbol in self.token2id:
                result.append(self.token2id[symbol])
            else:
                result.append(self.token2id['<UNK>'])

    result.append(self.token2id['<EOS>'])
    return result
```

Слово при этом просматривается слева направо, и сливается **первая** же пара, которая нашлась в `merges`. Допустим, в `merges` есть и `('h', 'e')`, и `('e', 'l')`. Тогда сольётся та, что стоит в слове раньше, даже если при обучении её выучили позже. Поэтому результат может и разойтись с тем разбиением, к которому пришло обучение.

```python
@dataclass
class BPETokenizer(BaseTokenizer):
    def __post_init__(self):
        super().__post_init__()
        self.merges = {}
        self.vocab = set(self.special_tokens)

    def get_pairs(self, word: List[str]) -> List[Tuple[str, str]]:
        return [(word[i], word[i+1]) for i in range(len(word)-1)]

    def train(self, texts: List[str], num_merges: int):
        word_freqs = defaultdict(int)
        all_chars = set()

        for text in texts:
            tokens = self.preprocess_text(text)
            for token in tokens:
                chars = list(token)
                word_freqs[' '.join(chars)] += 1
                all_chars.update(chars)

        for char in sorted(all_chars):
            if char not in self.token2id:
                idx = len(self.token2id)
                self.token2id[char] = idx
                self.id2token[idx] = char
                self.vocab.add(char)

        word_freqs = defaultdict(int)
        for text in texts:
            tokens = self.preprocess_text(text)
            for token in tokens:
                chars = list(token)
                word = ' '.join(chars)
                word_freqs[word] += 1

        print(f"Training BPE tokenizer for {self.language}...")
        for step in tqdm(range(num_merges)):
            pair_freqs = defaultdict(int)

            for word, freq in word_freqs.items():
                symbols = word.split()
                pairs = self.get_pairs(symbols)
                for pair in pairs:
                    pair_freqs[pair] += freq

            if not pair_freqs:
                break

            best_pair = max(pair_freqs.items(), key=lambda x: x[1])[0]
            new_token = ''.join(best_pair)

            self.merges[best_pair] = new_token
            self.vocab.add(new_token)

            if new_token not in self.token2id:
                idx = len(self.token2id)
                self.token2id[new_token] = idx
                self.id2token[idx] = new_token

            new_word_freqs = defaultdict(int)
            for word, freq in word_freqs.items():
                symbols = word.split()
                i = 0
                new_symbols = []
                while i < len(symbols):
                    if i < len(symbols)-1 and (symbols[i], symbols[i+1]) == best_pair:
                        new_symbols.append(new_token)
                        i += 2
                    else:
                        new_symbols.append(symbols[i])
                        i += 1
                new_word = ' '.join(new_symbols)
                new_word_freqs[new_word] += freq

            word_freqs = new_word_freqs

            if (step + 1) % 1000 == 0:
                print(f"Merges completed: {step+1}/{num_merges}")
                print(f"Current vocabulary size: {len(self.token2id)}")

    def tokenize(self, text: str) -> List[int]:
        tokens = self.preprocess_text(text)
        result = [self.token2id['<BOS>']]

        for token in tokens:
            symbols = list(token)

            while len(symbols) > 1:
                pairs = self.get_pairs(symbols)
                pair_to_merge = None
                for pair in pairs:
                    if pair in self.merges:
                        pair_to_merge = pair
                        break
                if not pair_to_merge:
                    break

                i = 0
                new_symbols = []
                while i < len(symbols):
                    if i < len(symbols)-1 and (symbols[i], symbols[i+1]) == pair_to_merge:
                        new_symbols.append(self.merges[pair_to_merge])
                        i += 2
                    else:
                        new_symbols.append(symbols[i])
                        i += 1
                symbols = new_symbols

            for symbol in symbols:
                if symbol in self.token2id:
                    result.append(self.token2id[symbol])
                else:
                    result.append(self.token2id['<UNK>'])

        result.append(self.token2id['<EOS>'])
        return result
```

Итак, чтобы превратить текст в токены, алгоритм рассыпает его на символы, а потом шаг за шагом сливает пары, заглядывая в готовый словарь слияний. Каждое слово в итоге записано цепочкой подслов, найденных при обучении.

Сколько раз алгоритм сольёт два токена в один, решает параметр `num_merges`. Чем больше слияний, тем крупнее и содержательнее кусочки, но если перестараться, можно потерять мелкие подробности.

На больших корпусах всё это работает хорошо и выручает модель, когда ей попадается редкое или вовсе не виданное слово: его складывают из подслов, то есть из более частых сочетаний букв. К тому же начинает BPE с отдельных символов, поэтому ему по силам любой язык, даже с самым непривычным и сложным алфавитом.

```python
en_bpe = BPETokenizer(language='en', vocab_size=32000)
ru_bpe = BPETokenizer(language='ru', vocab_size=32000)

n_samples = 80000
train_samples = dataset['train'].select(range(n_samples))
en_texts = [s['translation']['en'] for s in train_samples]
ru_texts = [s['translation']['ru'] for s in train_samples]

en_bpe.train(en_texts, num_merges=3000)
ru_bpe.train(ru_texts, num_merges=3000)

print(f"English vocabulary size: {len(en_bpe.token2id)}")
print(f"Russian vocabulary size: {len(ru_bpe.token2id)}")
```

```python
def test_tokenization(text: str, tokenizer: BPETokenizer):
    print(f"\nOriginal text: {text}")

    token_ids = tokenizer.tokenize(text)
    print(f"Token IDs: {token_ids}")

    tokens = [tokenizer.id2token[id] for id in token_ids]
    print(f"Tokens: {tokens}")

    return token_ids
```

```python
en_sample = dataset['train'][0]['translation']['en']
ru_sample = dataset['train'][0]['translation']['ru']

print("English tokenization:")
en_tokens = test_tokenization(en_sample, en_bpe)

print("\nRussian tokenization:")
ru_tokens = test_tokenization(ru_sample, ru_bpe)
```

В целом с редкими и сложными словами BPE управляется хорошо, а чем лучше токены, тем лучше и модели, которые на них учатся.

Но и обученный токенизатор порой чудит. Слово «useless» распалось у него на «us», «el» и «ess», а в «бесполезно» завёлся «бес», за которым идут «пол», «ез» и «но». Слияний мы сделали немного, а о границах морфем наша учебная программа не знает ничего.

Настоящие токенизаторы, например в библиотеке Hugging Face, грешат этим меньше: их строят на огромных корпусах, и слияний делают десятки тысяч.

---

## Готовим батчи
{: id="batch-preparation"}

Модель учится на батчах, то есть пачках предложений, и пачку ей собирает функция `prepare_batch`: она превращает последовательности токенов в массивы. Каждое предложение дополняется токеном `<PAD>` до одной и той же длины (`max_length=64`), а маска внимания подсказывает модели, что на эти пустые места смотреть не нужно.

Предложение из 24 токенов, например, станет вектором длины 64, у которого последние 40 элементов равны нулю, то есть номеру `<PAD>`. Без маски трансформеру не обойтись: механизм внимания добросовестно учёл бы и заполнители, которые ничего не значат, отчего исказились бы веса.

```python
def prepare_batch(batch: List[Dict],
                 src_tokenizer: BPETokenizer,
                 tgt_tokenizer: BPETokenizer,
                 max_length: int):

    src_texts = [item['translation']['en'] for item in batch]
    tgt_texts = [item['translation']['ru'] for item in batch]

    src_tokens = [src_tokenizer.tokenize(text) for text in src_texts]
    tgt_tokens = [tgt_tokenizer.tokenize(text) for text in tgt_texts]

    src_padded = []
    tgt_padded = []
    src_masks = []
    tgt_masks = []

    for src, tgt in zip(src_tokens, tgt_tokens):
        if len(src) > max_length:
            src_pad = src[:max_length]
            src_mask = [1] * max_length
        else:
            src_pad = src + [src_tokenizer.token2id['<PAD>']] * (max_length - len(src))
            src_mask = [1] * len(src) + [0] * (max_length - len(src))

        if len(tgt) > max_length:
            tgt_pad = tgt[:max_length]
            tgt_mask = [1] * max_length
        else:
            tgt_pad = tgt + [tgt_tokenizer.token2id['<PAD>']] * (max_length - len(tgt))
            tgt_mask = [1] * len(tgt) + [0] * (max_length - len(tgt))

        src_padded.append(src_pad)
        tgt_padded.append(tgt_pad)
        src_masks.append(src_mask)
        tgt_masks.append(tgt_mask)

    return {
        'src_tokens': np.array(src_padded),
        'tgt_tokens': np.array(tgt_padded),
        'src_mask': np.array(src_masks),
        'tgt_mask': np.array(tgt_masks)
    }
```

---

## Проверяем токенизатор
{: id="tokenizer-verification"}

```python
test_samples = dataset['train'].select(range(5))
prepared_data = prepare_batch(test_samples, en_bpe, ru_bpe, max_length=64)

print("Prepared batch shapes:")
for key, value in prepared_data.items():
    print(f"{key}: {value.shape}")

print("\nExample source tokens:")
print(prepared_data['src_tokens'][0])
print("\nCorresponding mask:")
print(prepared_data['src_mask'][0])
```

```python
def verify_bpe_tokenization(tokenizer: BPETokenizer, text: str):
    print(f"Original text: {text}")

    base_tokens = tokenizer.preprocess_text(text)
    print(f"\nBase tokenization: {base_tokens}")

    print(f"\nNumber of merges learned: {len(tokenizer.merges)}")
    print("Sample merges (first 5):")
    for pair, merged in list(tokenizer.merges.items())[:5]:
        print(f"{pair} -> {merged}")

    print(f"\nVocabulary size: {len(tokenizer.token2id)}")
    print("Sample vocabulary items (first 10):")
    for token, idx in list(tokenizer.token2id.items())[:10]:
        print(f"{token}: {idx}")

    tokens = tokenizer.tokenize(text)
    decoded = [tokenizer.id2token[id] for id in tokens]

    print(f"\nFinal tokenization:")
    print(f"Token IDs: {tokens}")
    print(f"Decoded tokens: {decoded}")

print("Testing English tokenizer:")
verify_bpe_tokenization(en_bpe, dataset['train'][0]['translation']['en'])
```

---

## Готовый токенизатор из Hugging Face
{: id="hugging-face-tokenizers"}

Хлопот вышло немало, а велосипед, который мы изобрели, едет медленно и вихляет. К счастью, программисты не любят изобретать его дважды. На деле куда проще взять готовый токенизатор с помощью `AutoTokenizer` из библиотеки `transformers`.

У модели `opus-mt-en-ru` уже есть словарь подслов, построенный как раз для этой пары языков, правда, соседним алгоритмом, Unigram из библиотеки SentencePiece. Служебные токены её токенизатор расставит сам, заглавные буквы сохранит, с редкими символами тоже справится. Функция `map` применяет его ко всему набору данных и берёт примеры целыми батчами, так выходит быстрее.

```python
from transformers import AutoTokenizer

def prepare_data_with_hf(
    dataset,
    model_name: str = "Helsinki-NLP/opus-mt-en-ru",
    max_length: int = 128,
    batch_size: int = 32
):

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def preprocess_function(examples):
        source_texts = [item['en'] for item in examples['translation']]
        target_texts = [item['ru'] for item in examples['translation']]

        source_encoding = tokenizer(
            source_texts,
            padding='max_length',
            truncation=True,
            max_length=max_length,
            return_tensors='np'
        )

        target_encoding = tokenizer(
            text_target=target_texts,
            padding='max_length',
            truncation=True,
            max_length=max_length,
            return_tensors='np'
        )

        return {
            'input_ids': source_encoding['input_ids'],
            'attention_mask': source_encoding['attention_mask'],
            'labels': target_encoding['input_ids'],
            'decoder_attention_mask': target_encoding['attention_mask']
        }

    processed_dataset = dataset['train'].map(
        preprocess_function,
        batched=True,
        batch_size=batch_size,
        remove_columns=dataset['train'].column_names
    )

    return processed_dataset, tokenizer
```

```python
processed_data, hf_tokenizer = prepare_data_with_hf(dataset)
```

---

## Сравниваем токенизаторы
{: id="comparing-tokenizers"}

```python
def print_custom_bpe_data_shape(prepared_data):
    print("\n" + "="*50)
    print("Custom BPE Tokenizer Data Structure:")
    print("Shape of prepared batches:")
    for key, array in prepared_data.items():
        print(f"{key}: {array.shape} (dtype: {array.dtype})")

    print("\nSample data from first batch:")
    print("Source tokens (first example):")
    print(prepared_data['src_tokens'][0])
    print("\nTarget tokens (first example):")
    print(prepared_data['tgt_tokens'][0])
    print("\nSource mask (first example):")
    print(prepared_data['src_mask'][0])
    print("="*50 + "\n")

def print_hf_data_details(processed_dataset, tokenizer):
    print("\n" + "="*50)
    print("Hugging Face Tokenizer Data Structure:")
    print(f"Dataset features: {processed_dataset.features}")
    print(f"Number of examples: {len(processed_dataset)}")

    first_example = processed_dataset[0]
    print("\nFirst example details:")
    print("Input IDs shape:", len(first_example['input_ids']))
    print("Decoded input:", tokenizer.decode(first_example['input_ids'], skip_special_tokens=True))
    print("Labels shape:", len(first_example['labels']))
    print("Decoded labels:", tokenizer.decode(first_example['labels'], skip_special_tokens=True))
    print("Attention mask sample:", first_example['attention_mask'][:10])
    print("="*50 + "\n")
```

```python
test_samples = dataset['train'].select(range(5))
prepared_data = prepare_batch(test_samples, en_bpe, ru_bpe, max_length=64)
print_custom_bpe_data_shape(prepared_data)


processed_data, hf_tokenizer = prepare_data_with_hf(dataset)
print_hf_data_details(processed_data, hf_tokenizer)
```

{% endraw %}
