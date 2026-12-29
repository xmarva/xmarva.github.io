---
layout: term
permalink: /glossary/wordpiece/
term: wordpiece
title: "WordPiece"
aka: "WordPiece tokenization, the tokenizer of BERT"
seo_title: "WordPiece, what ## means and how BERT cuts words"
seo_description: "How WordPiece cuts words into pieces, what the sign ## means, why a whole word may turn into [UNK], and how WordPiece differs from BPE. With code in Python."
answer: "WordPiece is a way to cut words into pieces for a language model. It was made at Google and is used by BERT, Google’s model of 2018 that analyses ready texts, for example finds names in them. A frequent word stays whole, a rare one falls into several pieces, and every piece that continues a word is marked with the sign ##."
draw:
  label: "Three words cut by the tokenizer of BERT. Strawberry becomes straw and ##berry, unbothered becomes un, ##bot and ##hered, neuroscience becomes ne, ##uro and ##science."
  cells:
    - { name: "strawberry", cells: ["+straw", "-##berry"] }
    - { name: "unbothered", cells: ["+un", "-##bot", "-##hered"] }
    - { name: "neuroscience", cells: ["+ne", "-##uro", "-##science"] }
  note: "Three words as BERT receives them. The filled piece opens a word. The sign ## on the others means that the piece continues the word and is joined to the one before it."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "What BERT receives and how it learns from it"
  - url: /blog/2026/transformers-from-scratch-01-tokenization/
    why: "How a vocabulary of pieces is built, step by step"
sources:
  - "Schuster, M., & Nakajima, K. (2012). [Japanese and Korean voice search](https://research.google/pubs/japanese-and-korean-voice-search/). ICASSP, 5149–5152."
  - "Wu, Y., Schuster, M., Chen, Z., et al. (2016). [Google’s neural machine translation system: bridging the gap between human and machine translation](https://arxiv.org/abs/1609.08144). arXiv."
  - "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). NAACL."
  - "Song, X., Salcianu, A., Song, Y., Dopson, D., & Zhou, D. (2021). [Fast WordPiece tokenization](https://arxiv.org/abs/2012.15524). EMNLP."
  - "Hugging Face. [WordPiece tokenization](https://huggingface.co/learn/llm-course/chapter6/6). LLM course."
near: [byte-pair-encoding, token, special-tokens, bert]
og_image: https://modelsofmind.com/assets/img/glossary/card-wordpiece.png
og_image_alt: "WordPiece, what ## means and how BERT cuts words"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What the sign ## means

A model has a vocabulary, a list of all the pieces it knows. Every piece has a number, and the model receives these numbers in place of the text. It also has to know where one word ends and the next begins.

WordPiece writes this into the piece itself. In BERT’s vocabulary `science` is a separate word with the number 2598, and `##science` is the end of a longer word and has the number 22274. For the model these are two different [tokens](/glossary/token/), that is, two different units of text. BERT has several versions, and here and below we take the one that keeps capital letters.

To get the text back, the program joins each piece that begins with ## to the one before it and removes the sign. More than a fifth of BERT’s vocabulary, 6,477 entries out of 28,996, are such continuations.

## How a word is cut

The vocabulary is put together in advance, and we’ll see how below. When the model reads a text, it no longer changes.

The tokenizer, the program that cuts the text, looks for the longest piece in the vocabulary with which the word begins. It cuts this piece off and does the same with the rest. Here is a short version of such a program.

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

Every line shows the pieces of a word, and True means that BERT’s own tokenizer gave the same ones. There is no word *strawberry* in the vocabulary, and its longest beginning there is `straw`. What is left is *berry*, and since it continues a word, the tokenizer looks for `##berry`.

The longest piece doesn’t always make sense. A person would divide *neuroscience* into *neuro* and *science*. But there is no `neuro` in the vocabulary, so the word begins with a meaningless `ne`.

## Why a whole word can get lost

The last line of the output shows [UNK], short for *unknown*. BERT’s vocabulary has no such emoji. When WordPiece can’t find some part of a word, it replaces the whole word with this mark. The word *good*, which the vocabulary does have, is lost together with the emoji.

This matters for reviews and messages, where people type an emoji right after a word. If you put a space before it, *good* stays, and only the emoji turns into [UNK]. Before training a model, count how many such marks there are in your texts.

## How the vocabulary is built

At first the vocabulary has only single letters, and the letters inside a word already carry the sign ##. Then the program joins them into pairs over and over, and every new piece goes into the vocabulary.

[BPE](/glossary/byte-pair-encoding/), the method used by GPT and Llama, works in the same way. The two methods differ in which pair they join first. BPE takes the one that occurs most often. WordPiece also counts the pair, and then divides this number by how many times each of its two parts occurs.

$$\text{score}(a, b) = \frac{\text{count}(ab)}{\text{count}(a) \cdot \text{count}(b)}$$

Here $$a$$ and $$b$$ are two pieces that stand side by side, $$\text{count}(ab)$$ says how many times the pair occurs in the texts, and $$\text{count}(a)$$ and $$\text{count}(b)$$ say how many times each piece occurs. Let us try it on eight words. The number next to a word in the code says how many times this word occurred.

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

The numbers after a pair are how often it occurs and its score. The pair *t* and *h* occurs 22 times, and BPE merges it first.

The pair *q* and *u* occurs only seven times, but these two letters are always together here. Its score is 7 / (7 · 7) = 0.143. The letter *t* begins a word 31 times, and in nine of them it is followed by an *o*. So the score of *t* and *h* is lower, 22 / (31 · 22) = 0.032, and WordPiece starts with *q* and *u*.

Google described the idea in its papers but never published the program that built BERT’s vocabulary, so the exact method isn’t known. The formula above was reconstructed from these papers by other authors. You can find it, for example, in the free course by Hugging Face, a company that publishes models and programs for working with them.

## WordPiece and BPE

| | WordPiece | BPE |
|---|---|---|
| Which pair is merged | the one with the highest score | the most frequent one |
| How a new word is cut | the longest piece from the vocabulary, again and again | the pairs are joined in the same order as when the vocabulary was built |
| What is marked | the continuation of a word, with ## | in GPT-2, the space before a word |
| A character that isn’t in the vocabulary | the whole word becomes [UNK] | in GPT-2, it is split into bytes, the small units in which a computer stores it, and all of them are in the vocabulary |
| Who uses it | BERT, DistilBERT, ELECTRA | GPT, Llama 3, Qwen |

## Capital letters and accents

BERT comes in two main versions. The one called *uncased* turns all letters into small ones and removes the accents before cutting, and the one called *cased* leaves them alone. In the [lesson on BERT](/blog/2026/transformer-architectures-01-bert/) the uncased version turned the end of the surname *Gordillo-Pagès* into the English word *pages*. If your task is to find names, take the cased one.

## Where it came from

Mike Schuster and Kaisuke Nakajima made WordPiece at Google for voice search in Japanese and Korean. Japanese is written without spaces between words, so there was no ready way to divide a text into words. In 2016 WordPiece came to Google’s translator, and in 2018 to BERT.

Later Google’s researchers found a way to cut a word by reading it once from beginning to end, without going back to try shorter pieces. On ordinary texts their program was on average eight times faster than the popular one by Hugging Face.
