---
layout: post
lang: ru
permalink: /ru/blog/2025/tokenization/
title: "Пишем токенизатор BPE на Python"
date: 2025-02-14 15:00:00
last_updated: 2026-10-31
description: "Прежде чем читать текст, модель делит его на токены, то есть слова и части слов. Делаем это сами на русских и английских фразах и сравниваем с готовым решением"
tags: [tokenization, bpe, algorithms, nlp]
categories: machine-learning
featured: false
og_image: https://modelsofmind.com/assets/posts/tfs/01/ru/cover.png
---
{% raw %}

*Токенизатор из этой статьи я писала для первой версии курса о трансформерах. В нынешнем курсе всё это сделано заново, с самого начала, каждое число проверено, а токенизаторы GPT-4o и Llama 3 разобраны до мелочей: [Токенизация и BPE с нуля](/blog/2026/transformers-from-scratch-01-tokenization/).*

## Зачем резать текст на кусочки
{: id="tokenization"}

[![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=plastic&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/qmarva/1-bpe-tokenization-algorithm-eng?scriptVersionId=231677033) [![Colab](https://img.shields.io/badge/Colab-F9AB00?style=plastic&logo=google-colab&logoColor=white)](https://colab.research.google.com/drive/1lmfuMdC8v-lXL_MuyC0uBewdLLCTQzCO?usp=sharing)

Почти любая работа с языком начинается одинаково. Прежде чем модель возьмётся за текст, его нужно разрезать на кусочки, *токены*. Кусочком может быть слово, часть слова или даже отдельная буква.

Когда-то обходились простыми средствами. Текст резали по пробелам, знаки препинания искали регулярными выражениями, а для сокращений писали правила вручную. С русским или финским, где у каждого слова множество форм, такие приёмы работали плохо. Да и в самом обычном тексте хватало какого-нибудь «хорошоооо» или фразы, где перемешаны два языка.

Сегодня почти всюду текст режут на *подслова*. Самый известный из таких алгоритмов — [BPE (byte-pair encoding, попарное слияние байтов)](https://arxiv.org/pdf/1508.07909). Название осталось от способа сжимать файлы, а сливать мы будем символы. Сначала напишем его сами, а потом возьмём готовый токенизатор из библиотеки Hugging Face.

Импортируем всё, что понадобится:

```python
import io
import re
import zipfile
from urllib.request import urlopen

import spacy
import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict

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

[Tatoeba](https://tatoeba.org/en/sentences/index) собирает предложения с переводами для тех, кто учит языки. Языков там уже больше 400, а пишут и правят всё добровольцы. Название японское: «татоэба» (例えば) значит «например».

Нам понадобятся только английские предложения и их русские переводы. Они короткие и житейские, вроде «Let's try something.» и «Давайте что-нибудь попробуем!». Скачаем их с [OPUS](https://opus.nlpl.eu/), собрания параллельных текстов. А работать с парами будем через библиотеку [Hugging Face Datasets](http://huggingface.co/docs/datasets/loading).

```python
TATOEBA_URL = "https://object.pouta.csc.fi/OPUS-Tatoeba/v2021-07-22/moses/en-ru.txt.zip"

def load_translation_dataset():
    print("Loading Tatoeba en-ru...")
    with urlopen(TATOEBA_URL) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))

    def read_sentences(name):
        with io.TextIOWrapper(archive.open(name), encoding="utf-8") as file:
            return [line.strip() for line in file]

    en_sentences = read_sentences("Tatoeba.en-ru.en")
    ru_sentences = read_sentences("Tatoeba.en-ru.ru")
    pairs = [{"en": en, "ru": ru} for en, ru in zip(en_sentences, ru_sentences)]
    dataset = DatasetDict({"train": Dataset.from_dict({"translation": pairs})})

    print("\nDataset structure:")
    print(dataset)

    print("\nData sample:")
    for i in range(2):
        print(f"EN: {dataset['train'][i]['translation']['en']}")
        print(f"RU: {dataset['train'][i]['translation']['ru']}\n")

    return dataset
```

```python
dataset = load_translation_dataset()
```

---

## Что за тексты нам достались
{: id="data-analysis"}

Сначала посмотрим, какой длины бывают предложения. Функция `analyze_dataset` считает слова в первой тысяче пар и рисует две гистограммы:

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

В английском предложении в среднем 7,2 слова, в русском 6,2. Большинство короче 15 слов. Самое длинное английское занимает 30 слов, самое длинное русское 28.

Зачем нам это знать? Потом мы выровняем все предложения по длине, и эту длину надо выбрать сейчас. Токенов выйдет больше, чем слов, поэтому возьмём с запасом, `max_length=64`. А то, что покороче, дополним пустыми токенами.

---

## Сначала токенизатор попроще
{: id="simple-tokenizer"}

Начнём с класса `BaseTokenizer`. Он готовит текст, заводит словарь и считает, как часто встречается каждый токен. BPE потом всё это унаследует.

Декоратор [@dataclass](https://docs.python.org/3/library/dataclasses.html) напишет конструктор за нас. Нам останется перечислить параметры: язык текста (`language`), наибольший размер словаря (`vocab_size`), наименьшую частоту, при которой токен попадает в словарь (`min_freq`), и список служебных токенов (`special_tokens`).

```python
@dataclass
class BaseTokenizer:
    language: str
    vocab_size: int
    min_freq: int = 2
    special_tokens: List[str] = None
```

Если `special_tokens` не указать, служебных будет четыре. `<PAD>` заполняет пустые места, `<UNK>` заменяет неизвестный символ, а `<BOS>` и `<EOS>` отмечают начало и конец текста.

Номера они получают раньше всех остальных, в методе `__post_init__`, который вызывается сразу после создания объекта. Поэтому `<PAD>` всегда 0, а `<UNK>` всегда 1. Словарь `token2id` переводит токен в номер, а `id2token` переводит номер обратно в токен.

```python
def __post_init__(self):
    self.special_tokens = self.special_tokens or ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
    self.token2id = {token: idx for idx, token in enumerate(self.special_tokens)}
    self.id2token = {idx: token for idx, token in enumerate(self.special_tokens)}
```

Метод `preprocess_text` приводит текст к строчным буквам и режет его регулярным выражением `r"\w+[\w']*|['’][a-z]+|[^\w\s]"`. На вид страшно, но разобрать его можно.

Первая часть находит слова, в том числе с апострофом внутри (`don't` → `["don't"]`). Вторая находит сокращения, которые с апострофа начинаются (`'s` → `["'s"]`), а третья отдельные знаки препинания (`"!"` → `["!"]`). Всех случаев это выражение не предусмотрит. С эмодзи и составными символами, например, может выйти что-нибудь странное.

```python
def preprocess_text(self, text: str) -> List[str]:
    tokens = re.findall(r"\w+[\w']*|['’][a-z]+|[^\w\s]", text.lower())
    return tokens
```

Метод `get_stats` считает, сколько раз встретился каждый токен. Для списка `["Hello, world!"]` получится счётчик с ключами `["hello", ",", "world", "!"]`.

По такому счётчику можно отбирать токены в словарь, если сверяться с `min_freq` и `vocab_size`. Наш учебный код оба параметра принимает, но ничего с ними не делает.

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

Функция `analyze_token_statistics` посчитает разные токены и покажет самые частые:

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

В тысяче английских предложений нашлось 1337 разных токенов, а в русских 2065. В русском больше приставок и окончаний, а значит, и словоформ. Для нашего токенизатора «кот», «кота» и «коту» — это три разных слова. А чаще всего в обоих языках встречаются точка и запятая.

Плохо то, что слова токенизатор не делит. Каждая редкая форма занимает в словаре отдельное место, а слово, которого при обучении не было, останется неизвестным. BPE решает и то, и другое.

---

## Как работает BPE
{: id="bpe-tokenization-algorithm"}

**BPE** раз за разом находит самую частую пару соседних символов и сливает её в один токен. Больше он не делает ничего. Сначала сольются частые пары букв, потом пары пар, и понемногу сложится словарь подслов. А редкое слово токенизатор разберёт на знакомые части.

### Класс BPETokenizer
{: id="bpetokenizer-class"}

Он наследует от `BaseTokenizer`, поэтому параметры `language`, `vocab_size`, `min_freq` и `special_tokens` заново писать не надо.

```python
@dataclass
class BPETokenizer(BaseTokenizer):
```

### Начальное состояние
{: id="initialization"}

Метод `__post_init__` сначала вызывает родительский, и тот заводит общие словари вроде `token2id`. Потом добавляет словарь `merges`, где будет записано, какая пара во что слилась (`('h', 'e')` → `'he'`). И ещё множество `vocab`. Туда по ходу обучения попадут все токены, а пока там одни служебные.

```python
def __post_init__(self):
    super().__post_init__()
    self.merges = {}
    self.vocab = set(self.special_tokens)
```

### Пары соседних символов
{: id="generating-character-pairs"}

Метод `get_pairs` раскладывает слово на пары соседей. Из `['h', 'e', 'l', 'l', 'o']` получится `[('h', 'e'), ('e', 'l'), ('l', 'l'), ('l', 'o')]`. Среди таких пар мы и будем искать самую частую.

```python
def get_pairs(self, word: List[str]) -> List[Tuple[str, str]]:
    return [(word[i], word[i+1]) for i in range(len(word)-1)]
```

---

## Обучаем токенизатор
{: id="training-the-tokenizer"}

Обучает токенизатор метод `train`. Сначала он делит каждое слово на символы и считает, как часто оно встречается. Токен `"hello"` превращается в запись `'h e l l o'`, и каждый раз, когда он попадается в тексте, её счётчик прибавляет единицу. Заодно метод собирает все разные символы, какие нашёл.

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

Каждый символ получает номер. Теперь его можно записать, даже если он ни с чем не сольётся.

```python
for char in sorted(all_chars):
    if char not in self.token2id:
        idx = len(self.token2id)
        self.token2id[char] = idx
        self.id2token[idx] = char
        self.vocab.add(char)
```

Дальше начинается цикл слияний. На каждом шаге метод считает, как часто встречается каждая пара соседей, и берёт самую частую. Допустим, это `('l', 'l')` из слова `hello`. Новый токен `'ll'` попадает во все словари, а слова переписываются: вместо `'h e l l o'` получится `'h e ll o'`. На следующем шаге `'ll'` уже и сам может войти в пару.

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

Сколько будет слияний, решает параметр `num_merges`. Чем их больше, тем крупнее кусочки. Если пары кончились раньше, обучение останавливается.

---

### Разбиваем текст на токены
{: id="text-tokenization"}

Метод `tokenize` превращает текст в номера. Он режет текст на слова и знаки, делит каждое слово на символы и сливает их по словарю `merges`. Если там есть `('l', 'l')`, то `['h', 'e', 'l', 'l', 'o']` превратится в `['h', 'e', 'll', 'o']`, а потом дойдёт очередь до оставшихся пар.

Символ, которого в словаре нет (скажем, `'#'`), заменяется на `<UNK>`. По краям встают `<BOS>` и `<EOS>`.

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

Одно место здесь упрощено. Слово просматривается слева направо, и сливается **первая** же пара, которая нашлась в `merges`. Допустим, там есть и `('h', 'e')`, и `('e', 'l')`. Тогда сольётся та, что стоит в слове раньше, даже если при обучении её выучили позже. Поэтому результат может и не совпасть с тем разбиением, к которому пришло обучение.

Вот весь класс целиком:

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

Обучим два токенизатора, английский и русский, на 80 000 предложений. Каждый сделает по 3000 слияний:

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

Посмотрим, во что превратится первое предложение набора. В нём есть слово «useless», а в переводе «бесполезно»:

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

«Useless» наш токенизатор разрезал на «us», «el» и «ess». А в слове «бесполезно» он нашёл беса, за которым идут «пол», «ез» и «но». О границах морфем программа не знает ничего. Да ещё из-за нашего упрощения буквы сливаются с начала слова, и «us» получается раньше всего остального.

У настоящих токенизаторов такое бывает реже. Пары они сливают в том порядке, в каком выучили, а учатся на огромных корпусах и делают десятки тысяч слияний.

---

## Готовим батчи
{: id="batch-preparation"}

Модель учится на батчах, то есть пачках предложений, и все предложения в пачке должны быть одной длины. Функция `prepare_batch` дополняет короткие токеном `<PAD>` до `max_length=64`, а слишком длинные обрезает. Предложение из 24 токенов станет вектором длины 64, у которого последние 40 элементов равны нулю, то есть номеру `<PAD>`.

Вместе с токенами функция возвращает маску внимания. Единицы в ней стоят там, где настоящие токены, а нули на пустых местах. Без маски модель приняла бы заполнители за слова.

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

Соберём батч из пяти предложений. В каждом массиве должно получиться пять строк по 64 числа, а нули в маске должны начинаться там же, где кончается предложение:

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

А эта функция показывает, как одно предложение превращается из слов в номера. Заодно она печатает первые пять слияний, которые выучил токенизатор:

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

Наш токенизатор медленный, да и слова режет, как мы видели, странно. Когда токенизатор нужен для дела, куда проще взять готовый с помощью `AutoTokenizer` из библиотеки `transformers`.

У модели `opus-mt-en-ru` уже есть словарь подслов, построенный как раз для этой пары языков. Алгоритм там, правда, другой, Unigram из библиотеки SentencePiece. Служебные токены её токенизатор расставит сам, заглавные буквы сохранит, с редкими символами тоже справится. Функция `map` применяет его ко всему набору данных и берёт примеры целыми батчами, так выходит быстрее.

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

## Сравним, что получает модель
{: id="comparing-tokenizers"}

Напечатаем рядом, что готовит для модели наш токенизатор и что готовый:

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

Устроены данные одинаково: номера токенов и маска для английской стороны, номера и маска для русской. Только у нас предложения дополнены до 64 токенов, а здесь до 128. И ещё русские номера называются `labels`, потому что именно их модель будет учиться предсказывать.

{% endraw %}
