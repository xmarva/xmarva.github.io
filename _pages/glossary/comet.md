---
layout: term
permalink: /glossary/comet/
term: comet
title: "COMET"
aka: "COMET metric, neural translation metric"
seo_title: "COMET, a neural network that marks translations"
seo_description: "COMET is a neural network trained to mark translations the way people do. How it works, what it catches that BLEU misses, where it is wrong, and how to use it."
answer: "COMET is a neural network that marks machine translation. It is given the original sentence, the translation and a human translation, and it answers with a number, usually from 0 to 1. It learned this from many thousands of marks that people gave to translations. COMET compares meaning, so a good translation in other words gets a high mark. In comparisons with professional translators it agrees with them more often than counts of matching words do."
draw:
  label: "How many pairs of translation systems out of 105 each metric put in the same order as professional translators. BLEU 82, chrF 89, COMET 93."
  rows:
    - { name: "BLEU", width: 78, text: "82", rest: true }
    - { name: "chrF", width: 85, text: "89", rest: true }
    - { name: "COMET", width: 89, text: "93" }
  note: "We took 15 translation systems, which make 105 pairs. The bars show in how many pairs each metric named the same system as better that professional translators did."
lessons:
  - url: /blog/2026/transformers-from-scratch-04-evaluation/
    why: "COMET opened up and run on a real set of translations"
sources:
  - "Rei, R., Stewart, C., Farinha, A. C., & Lavie, A. (2020). [COMET: a neural framework for MT evaluation](https://arxiv.org/abs/2009.09025). EMNLP."
  - "Amrhein, C., & Sennrich, R. (2022). [Identifying weaknesses in machine translation metrics through minimum Bayes risk decoding: a case study for COMET](https://aclanthology.org/2022.aacl-main.83/). AACL."
near: [bleu, chrf, paired-bootstrap, encoder]
og_image: https://modelsofmind.com/assets/img/glossary/card-comet.png
og_image_alt: "COMET, a neural network that marks translations"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How COMET works

The older metrics [BLEU](/glossary/bleu/) and [chrF](/glossary/chrf/) count matching words and letters. For them “perhaps” and “maybe” are simply different words.

COMET works in another way.

1. A large network that was trained on texts in a hundred languages reads three sentences one by one, the original, the translation and the reference, that is, a translation made by a person. It turns each into a vector, a list of numbers that describes the meaning.
2. A small network compares these vectors and gives the mark.

Both networks learned from people’s marks, and for the large one this was extra training. At the yearly WMT competition of translation systems judges gave marks from 0 to 100, and COMET was trained to predict them. It was made in 2020 by Ricardo Rei and colleagues at Unbabel.

There is also a version that needs no human translation, only the original and the machine one. It is called CometKiwi, and it is useful when there is nothing to compare with.

## A test with broken translations

In our course we took English sentences, each with two correct Russian translations made by people. We spoiled the first translation on purpose and compared it with the same translation unspoiled. Below are the average marks, BLEU from 0 to 100, COMET from 0 to 1.

| What we compared with the first translation | BLEU | COMET |
|---|---|---|
| the second correct translation | 42 | 0.95 |
| the first one without the word “not” | 60 | 0.92 |
| the first one without its last word | 64 | 0.80 |
| the first one with the name Tom changed to John | 66 | 0.97 |

On average BLEU put all three kinds of spoiled sentences above correct ones in other words. COMET on average put the correct ones above sentences without “not” and sentences without the last word. But it didn’t notice the changed name, 0.97 against 0.95. This is a known weakness. Chantal Amrhein and Rico Sennrich showed in 2022 that COMET often misses mistakes in names and numbers.

## How to use COMET

- **Compare systems with each other on the same texts.** A mark of 0.85 on its own doesn’t mean “85% right”. The marks lie close together, and good systems often differ by a hundredth.
- **Name the version of the model.** The marks of different versions can’t be compared. A common one is `wmt22-comet-da`.
- **Check names and numbers separately.** This can be done by a simple program that compares the digits in the two texts.
- **Check that the answer is in the right language.** COMET gives a tolerable mark even to a sentence that was left untranslated. In our test such sentences got 0.62 on average.

A difference of a hundredth may also be chance. It can be checked with the [paired bootstrap](/glossary/paired-bootstrap/).
