---
layout: post
title: "Byte-pair encoding: writing a BPE tokenizer in Python"
date: 2025-02-14 15:00:00
last_updated: 2026-10-31
description: "Byte-pair encoding written in Python step by step, trained on English–Russian sentences from Tatoeba and compared with the tokenizers of Hugging Face."
tags: [tokenization, bpe, algorithms, nlp]
categories: machine-learning
featured: false
og_image: https://modelsofmind.com/assets/posts/tfs/01/cover.png
---

*This post is from the first version of my Transformer course. The current course covers the same ground from scratch, with every number checked and the tokenizers of GPT-4o and Llama 3 taken apart: [Tokenization and BPE from scratch](/blog/2026/transformers-from-scratch-01-tokenization/).*

## Why text is cut into pieces
{: id="tokenization"}

[![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=plastic&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/qmarva/1-bpe-tokenization-algorithm-eng?scriptVersionId=231677033) [![Colab](https://img.shields.io/badge/Colab-F9AB00?style=plastic&logo=google-colab&logoColor=white)](https://colab.research.google.com/drive/1lmfuMdC8v-lXL_MuyC0uBewdLLCTQzCO?usp=sharing)

Almost any work with language starts the same way. Before a model can take a text, the text has to be cut into pieces, *tokens*. A piece can be a word, a part of a word or a single character.

People used to manage with simple tools. They split text at the spaces, found punctuation with regular expressions and wrote rules for abbreviations by hand. In Russian or Finnish, where every word has many forms, this worked badly. Even ordinary text had its "gooood" and its sentences in two languages at once.

Today most models cut text into *subwords*. The best known algorithm for it is [BPE (byte-pair encoding)](https://arxiv.org/pdf/1508.07909). The name comes from a method of compressing files, though here we will merge characters. First we will write it ourselves, and then take a ready-made tokenizer from the Hugging Face library.

We start by importing everything we need:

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

## Sentences from Tatoeba
{: id="loading-data"}

[Tatoeba](https://tatoeba.org/en/sentences/index) is a free collection of example sentences with translations for people who are learning languages. It covers more than 400 of them and is written and corrected by volunteers, who are known as Tatoebans. The name is Japanese: «tatoeba» (例えば) means "for example". [Artetxe and Schwenk (2019)](https://arxiv.org/abs/1812.10464) took sentences from it for a test of multilingual models.

We need only the English sentences and their Russian translations. They are short and everyday: "Let's try something." → "Давайте что-нибудь попробуем!". We will download them from [OPUS](https://opus.nlpl.eu/), a collection of parallel texts, and work with the pairs through the [Hugging Face Datasets](http://huggingface.co/docs/datasets/loading) library.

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

## How long the sentences are
{: id="data-analysis"}

The function `analyze_dataset` counts the words in the first thousand pairs and draws two histograms:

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

An English sentence has 7.2 words on average, a Russian one 6.2. Most are shorter than 15 words. The longest English sentence has 30 words, the longest Russian one 28.

We need this because later every sentence will be brought to the same length, and that length has to be chosen now. There will be more tokens than words, so I take `max_length=64`, with room to spare. Shorter sentences will be filled up with empty tokens.

---

## A simple tokenizer first
{: id="simple-tokenizer"}

We start with a class called `BaseTokenizer`. It prepares the text, sets up the vocabulary and counts how often each token occurs. BPE will inherit all of this.

The [@dataclass](https://docs.python.org/3/library/dataclasses.html) decorator writes the constructor for us. What is left is to list the parameters: the language of the text (`language`), the largest size of the vocabulary (`vocab_size`), the lowest frequency at which a token gets into it (`min_freq`), and the list of special tokens (`special_tokens`).

```python
@dataclass
class BaseTokenizer:
    language: str
    vocab_size: int
    min_freq: int = 2
    special_tokens: List[str] = None
```

If `special_tokens` is not given, there will be four. `<PAD>` fills empty places, `<UNK>` stands for an unknown symbol, and `<BOS>` and `<EOS>` mark the beginning and the end of the text.

They get their numbers before all the others, in the method `__post_init__`, which runs right after the object is created. So `<PAD>` is always 0 and `<UNK>` is always 1. The dictionary `token2id` turns a token into its number, and `id2token` turns the number back into the token.

```python
def __post_init__(self):
    self.special_tokens = self.special_tokens or ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]
    self.token2id = {token: idx for idx, token in enumerate(self.special_tokens)}
    self.id2token = {idx: token for idx, token in enumerate(self.special_tokens)}
```

The method `preprocess_text` lowercases the text and cuts it with the regular expression `r"\w+[\w']*|['’][a-z]+|[^\w\s]"`. It looks frightening, but it comes apart into three pieces.

The first finds words, including those with an apostrophe inside (`don't` → `["don't"]`). The second finds contractions that begin with an apostrophe (`'s` → `["'s"]`), and the third finds single punctuation marks (`"!"` → `["!"]`). It won't cover every case: emoji and compound symbols may come out strange.

```python
def preprocess_text(self, text: str) -> List[str]:
    tokens = re.findall(r"\w+[\w']*|['’][a-z]+|[^\w\s]", text.lower())
    return tokens
```

The method `get_stats` counts how many times each token occurred. For the list `["Hello, world!"]` it returns a counter with the keys `["hello", ",", "world", "!"]`.

Such a counter can be used to choose tokens for the vocabulary, according to `min_freq` and `vocab_size`. Our teaching code accepts both parameters but doesn't do that selection.

```python
def get_stats(self, examples: List[str]) -> Counter:
    counter = Counter()
    for text in examples:
        tokens = self.preprocess_text(text)
        counter.update(tokens)
    return counter
```

Now everything goes into one class:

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

The function `analyze_token_statistics` counts the unique tokens and shows the most frequent ones:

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

A thousand English sentences hold 1337 unique tokens, the Russian ones 2065. Russian has more prefixes and endings, and so more forms of each word. The full stop and the comma are at the top in both languages. The quotation mark `"` is more frequent in the English half, 146 times, probably because of how the sentences were translated.

This tokenizer has two weak points. It lowercases everything, so the difference between a name and a common word may be lost.

And it never divides a word. Every rare form takes its own place in the vocabulary, and a word that was not in the training text stays unknown. BPE takes care of the second problem.

---

## How BPE works
{: id="bpe-tokenization-algorithm"}

*BPE* finds the most frequent pair of neighbouring symbols and merges it into one token, again and again, and does nothing else. Frequent pairs of letters merge first, then pairs of pairs, and little by little a vocabulary of subwords builds up. A rare word is taken apart into pieces the tokenizer knows. And since everything starts from single characters, it works for any language and any alphabet.

### The BPETokenizer class
{: id="bpetokenizer-class"}

It inherits from `BaseTokenizer`, so the parameters `language`, `vocab_size`, `min_freq` and `special_tokens` are already there.

```python
@dataclass
class BPETokenizer(BaseTokenizer):
```

### The initial state
{: id="initialization"}

The method `__post_init__` first calls the parent's, which sets up the shared dictionaries such as `token2id`. Then it adds a dictionary, `merges`, which will record which pair became what (`('h', 'e')` → `'he'`), and a set, `vocab`. All the tokens will go into that set during training; for now it holds only the special ones.

```python
def __post_init__(self):
    super().__post_init__()
    self.merges = {}
    self.vocab = set(self.special_tokens)
```

### Pairs of neighbouring characters
{: id="generating-character-pairs"}

The method `get_pairs` splits a word into pairs of neighbours. From `['h', 'e', 'l', 'l', 'o']` it returns `[('h', 'e'), ('e', 'l'), ('l', 'l'), ('l', 'o')]`. Among such pairs we will look for the most frequent one.

```python
def get_pairs(self, word: List[str]) -> List[Tuple[str, str]]:
    return [(word[i], word[i+1]) for i in range(len(word)-1)]
```

---

## Training the tokenizer
{: id="training-the-tokenizer"}

The tokenizer is trained by the method `train`. It starts by dividing each token into characters and counting how often the token occurs: `"hello"` is written as `'h e l l o'`, and every time it turns up in the text, its counter goes up by one. Along the way the method collects all the different characters it has met.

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

Every character gets a number of its own, so it can be written down even if it never merges with anything.

```python
for char in sorted(all_chars):
    if char not in self.token2id:
        idx = len(self.token2id)
        self.token2id[char] = idx
        self.id2token[idx] = char
        self.vocab.add(char)
```

Then the loop of merges begins. At each step the method counts all the pairs of neighbours and takes the most frequent one.

Say it is `('l', 'l')` from the word `hello`. The new token `'ll'` goes into `merges`, `vocab`, `token2id` and `id2token`, and the words are rewritten: `'h e l l o'` becomes `'h e ll o'`. At the next step `'ll'` can become part of a pair itself.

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

The parameter `num_merges` sets the number of merges: the more there are, the larger the pieces. If the pairs run out earlier, training stops. The full class below also prints its progress every 1000 iterations.

---

### Turning text into tokens
{: id="text-tokenization"}

The method `tokenize` turns text into numbers. It cuts the text with `preprocess_text`, splits each token into characters and merges them using `merges`. If `('l', 'l')` is there, `['h', 'e', 'l', 'l', 'o']` becomes `['h', 'e', 'll', 'o']`, and then the remaining pairs have their turn.

A character that is not in the vocabulary (`'#'`, say) is replaced with `<UNK>`. `<BOS>` goes in front of the result and `<EOS>` after it.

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

One thing here is simplified. The word is read left to right, and the *first* pair found in `merges` is merged. If `merges` contains both `('h', 'e')` and `('e', 'l')`, the one that comes first in the word wins, even if it was learned later. So the result can differ from the splits the training arrived at.

Here is the whole class:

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

Now we train two tokenizers, one English and one Russian, on 80,000 sentences, with 3,000 merges each:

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

And look at what becomes of the first sentence in the dataset:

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

It contains the word "useless", which our tokenizer cuts into "us", "el" and "ess". In its translation, "бесполезно", it finds "бес", the Russian for a demon, followed by "пол", "ез" and "но". The program knows nothing about the boundaries of morphemes, and 3,000 merges is not many.

In real tokenizers, Hugging Face's among them, this happens less often: they learn from enormous corpora and make tens of thousands of merges.

---

## Preparing batches
{: id="batch-preparation"}

A model learns from batches of sentences, and all the sentences in a batch must have the same length. The function `prepare_batch` fills the short ones up to `max_length=64` with the `<PAD>` token and cuts the ones that are too long. A sentence of 24 tokens becomes a vector of length 64 whose last 40 elements are zeros, the number of `<PAD>`.

Together with the tokens the function returns an attention mask, with ones where there are real tokens and zeros in the empty places. Without it, attention would take the padding for words.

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

## Checking the tokenizer
{: id="tokenizer-verification"}

We put five sentences into a batch. Each array should have five rows of 64 numbers, and the zeros in the mask should begin where the sentence ends:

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

This function shows one sentence on its way from words to numbers. It also prints the first five merges the tokenizer learned:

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

## A ready-made tokenizer from Hugging Face
{: id="hugging-face-tokenizers"}

Our tokenizer is slow, and it cuts words strangely, as we have seen. For real work it is much easier to take a ready-made one, with `AutoTokenizer` from the `transformers` library.

The model `opus-mt-en-ru` already has a subword vocabulary built for this pair of languages, though with another algorithm, Unigram from the SentencePiece library. Its tokenizer adds the special tokens itself, keeps capital letters and copes with rare symbols. The `map` function applies it to the whole dataset in batches, which is faster.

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

## What the model receives
{: id="comparing-tokenizers"}

Let's print what our tokenizer prepares for the model next to what the ready-made one does:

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

The data are built the same way, as token numbers and a mask for the English side and for the Russian side. Ours are padded to 64 tokens, and these to 128. The Russian numbers are also called `labels` here, because they are what the model will learn to predict.
