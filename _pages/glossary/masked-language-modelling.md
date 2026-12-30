---
layout: term
permalink: /glossary/masked-language-modelling/
term: masked-language-modelling
title: "Masked language modelling"
aka: "MLM, masked language modeling, cloze task"
seo_title: "Masked language modelling, learning by filling gaps"
seo_description: "Masked language modelling hides some words of a text and asks a model to restore them from both sides. Why it suits BERT and doesn’t suit chatbots, with Python."
answer: "Masked language modelling is a way of teaching a language model in which some words of a text are hidden and the model has to restore them. It may look at the words on both sides of the gap. The answers are in the text itself, so any text can be used without preparation. BERT, a model that reads texts and helps to search and sort them, was trained in this way."
draw:
  label: "How often the hidden word is restored. 14% from one word before it, 17% from two words before it, 21% from one word on each side."
  rows:
    - { name: "one word before", width: 67, text: "14%", rest: true }
    - { name: "two words before", width: 81, text: "17%", rest: true }
    - { name: "both sides", width: 100, text: "21%" }
  note: "How often a simple program restores a hidden word in Python’s manual. It sees one word before the gap, then two words before it, then one word on each side."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "BERT fills in the blanks, with probabilities for each guess"
  - url: /blog/2026/transformer-architectures-02-modernbert/
    why: "What a newer version of BERT kept from this method and what it changed"
sources:
  - "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2018). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). NAACL 2019."
  - "Taylor, W. L. (1953). [“Cloze procedure”: a new tool for measuring readability](https://doi.org/10.1177/107769905303000401). Journalism Quarterly, 30(4), 415–433."
near: [bert, pretraining, causal-mask, encoder]
og_image: https://modelsofmind.com/assets/img/glossary/card-masked-language-modelling.png
og_image_alt: "Masked language modelling, learning by filling gaps"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## An exercise from language courses

People have been given such exercises for a long time. In 1953 Wilson Taylor proposed to measure how clear a text is by hiding some of its words and asking readers to restore them. He called this the cloze procedure. The authors of BERT remembered this name when they described their method.

Try it yourself with *She took ___, because it was raining*. After *She took* almost anything may follow, and the end of the sentence suggests that it was an umbrella.

## Do both sides help

Let us check this with a very simple program. There is no neural network in it, it only counts words. It reads 70 thousand words of Python’s manual and remembers which word stood after which, and which stood between which two. Then it restores the words in a part of the manual it hasn’t seen. If it hasn’t met such a pair of neighbours, it goes by the word before.

```python
import re
from collections import Counter, defaultdict
from pydoc_data.topics import topics  # the manual that comes with Python

words = re.findall(r"[a-z]+", " ".join(topics.values()).lower())
seen, new = words[:-10_000], words[-10_000:]
print(f"{len(seen):,} words to learn from")

before = defaultdict(Counter)    # what comes after this word
two = defaultdict(Counter)       # what comes after these two
between = defaultdict(Counter)   # what stands between these two
for first, left, word, right in zip(seen, seen[1:], seen[2:], seen[3:]):
    before[left][word] += 1
    two[first, left][word] += 1
    between[left, right][word] += 1

hits = Counter()
for first, left, word, right in zip(new, new[1:], new[2:], new[3:]):
    simple = before[left].most_common(1)
    for name, found in (("one word before the gap", simple),
                        ("two words before the gap", two[first, left].most_common(1)),
                        ("one word on each side", between[left, right].most_common(1))):
        best = found or simple   # an unknown pair, so go by the word before
        hits[name] += bool(best) and best[0][0] == word
for name, count in hits.items():
    print(f"{name:25} {count / len(new):.0%} right")
```

<pre class="gl-out" markdown="0"><code>70,153 words to learn from
one word before the gap   14% right
two words before the gap  17% right
one word on each side     21% right</code></pre>

When it knows only the word before the gap, it is right in 14% of cases, and when it knows two words before it, in 17%. When it knows one word on each side, it is right in 21%. In the last two cases it knows two words, but the word after the gap helps more. This is the reason for the method.

## How it is done in BERT

BERT works with [tokens](/glossary/token/), that is, words and pieces of words. In every text 15% of them are chosen at random, and the model’s error is computed only for these.

Most of the chosen ones, 80%, are replaced with the mark `[MASK]`. Another 10% are replaced with a random token, and the last 10% stay as they are. If only marks were used, the model would learn to work with texts full of `[MASK]`, and in real texts there are none.

The error is [cross-entropy](/glossary/cross-entropy/). The less probability the model gave to the hidden word, the larger it is.

## Why chatbots are trained differently

A model that writes text has nothing to look at on the right, because the next words don’t exist yet. So GPT and other models that answer questions learn to predict the next word from those before it. The [causal mask](/glossary/causal-mask/) hides the rest from them.

Predicting the next word also has an advantage of its own. In BERT only 15% of the words in a text give an exercise at a time, and in GPT each word does.

| | Masked words | Next word |
|---|---|---|
| Sees | both sides of the gap | only what is before |
| Exercises from a text of 100 tokens | about 15 | about 99 |
| Good at | reading, searching, sorting | writing |
| Example | BERT | GPT |

The word *mask* has two different meanings here. In masked language modelling a word is taken out of the text, and the causal mask forbids looking ahead.

## Where it is used today

Models trained in this way turn texts into lists of numbers for [search](/glossary/embedding/), sort emails and reviews, find names and dates in documents. They are small, fast and work well when nothing has to be written. The method is also used outside language. ESM models from Meta restore hidden parts of proteins, and this helps to predict their properties.
