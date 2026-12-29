---
layout: term
permalink: /glossary/byte-pair-encoding/
term: byte-pair-encoding
title: Byte-pair encoding
aka: BPE
seo_title: Byte-pair encoding (BPE), step by step
seo_description: "How the BPE algorithm builds a tokenizer’s vocabulary: merge pairs yourself on three words, read it in Python and compare BPE with WordPiece and Unigram."
answer: Byte-pair encoding builds the vocabulary by which a language model cuts text into pieces called tokens. It starts from single letters, merges the most frequent pair of neighbours again and again, and stops when the vocabulary has reached the size you want.
play:
  words: [[understanding, 5], [misunderstanding, 3], [understand, 4]]
  merges: 12
  next: Most frequent pair
  done: The pairs that are left occur three times each. We stop here.
  made: Added to the vocabulary
  step: Merge the pair
  restart: Start over
  note: Three words, spelled out in letters, with the number of times each occurred. Press the button and watch the stem they share grow out of letters. Nobody told the algorithm about roots and endings, it only counts pairs.
lessons:
  - url: /blog/2026/transformers-from-scratch-01-tokenization/
    why: "BPE written from scratch and trained on half a million sentence pairs"
sources:
  - "Gage, P. (1994). A new algorithm for data compression. *The C Users Journal*, 12(2), 23–38."
  - "Sennrich, R., Haddow, B., & Birch, A. (2016). [Neural machine translation of rare words with subword units](https://arxiv.org/abs/1508.07909). ACL."
  - "Kudo, T. (2018). [Subword regularization: improving neural network translation models with multiple subword candidates](https://arxiv.org/abs/1804.10959). ACL."
  - "Petrov, A., La Malfa, E., Torr, P., & Bibi, A. (2023). [Language model tokenizers introduce unfairness between languages](https://arxiv.org/abs/2305.15425). NeurIPS."
near: [rope, perplexity]
og_image: https://modelsofmind.com/assets/img/glossary/card-byte-pair-encoding.png
og_image_alt: Byte-pair encoding (BPE), step by step
last_modified_at: 2026-12-29
---

{% include glossary/byte-pair-encoding.liquid %}

## How the vocabulary is built

1. Spell every word in letters. The sign `▁` marks its beginning.
2. Count how often each pair of symbols stands side by side. A word that occurred five times casts five votes.
3. Merge the most frequent pair into one symbol wherever it stands, and add that symbol to the vocabulary.
4. Repeat until the vocabulary is as large as you want. GPT-2 has 50,257 tokens, GPT-4o about two hundred thousand.

## In Python

```python
from collections import Counter

words = {"▁understanding": 5, "▁misunderstanding": 3, "▁understand": 4}
words = {tuple(word): count for word, count in words.items()}


def merge(word, pair):
    pieces = []
    for piece in word:
        if pieces and (pieces[-1], piece) == pair:
            pieces[-1] += piece
        else:
            pieces.append(piece)
    return tuple(pieces)


for step in range(12):
    pairs = Counter()
    for word, count in words.items():
        for pair in zip(word, word[1:]):
            pairs[pair] += count
    best = max(pairs, key=lambda pair: (pairs[pair], pair))
    words = {merge(word, best): count for word, count in words.items()}

for word in words:
    print(*word)
```

<pre class="gl-out" markdown="0"><code>▁understanding
▁ m i s understand ing
▁understand</code></pre>

The sign ▁ stands for the space before a word. After twelve merges the two frequent words are whole, and the rare one is still made of pieces.

## How a new word is cut

There is nothing left to count. The word is spelled in letters and the learned merges are replayed in the order in which they were found. A word nobody has seen before falls into familiar pieces, at worst into single letters.

GPT-2 and many models after it start from bytes. There are only 256 different bytes, and a computer writes every character with them, so any string can be cut, emoji included.

## What another language costs

Take the sentence *The researcher said she was exhausted* and its Russian translation, *Исследовательница сказала, что вымоталась*. This is how many tokens they take.

| Model | Vocabulary | English | Russian |
|---|---|---|---|
| GPT-2 | 50,257 | 7 | 46 |
| GPT-4 | 100,263 | 7 | 19 |
| Llama 3 | 128,256 | 7 | 14 |
| DeepSeek-V3 | 128,815 | 7 | 14 |
| GPT-4o | 200,000 | 7 | 11 |

As vocabularies grew, they found room for Russian syllables, and the same sentence now takes a quarter of the tokens. The work of a model is paid for by their number, so it also costs four times less.

## BPE, WordPiece and Unigram

WordPiece and Unigram are two other ways to build a vocabulary.

| | BPE | WordPiece | Unigram |
|---|---|---|---|
| Starts from | letters or bytes | letters | a large vocabulary, which it prunes |
| Picks | the most frequent pair | the pair whose parts are rarely seen apart | the piece that is easiest to remove from the vocabulary |
| Used by | GPT, Llama 3, DeepSeek-V3 | BERT | T5 |
