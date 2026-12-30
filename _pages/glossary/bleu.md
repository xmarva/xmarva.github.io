---
layout: term
permalink: /glossary/bleu/
term: bleu
title: "BLEU"
aka: "BLEU score, bilingual evaluation understudy"
seo_title: "BLEU score, how a translation is marked by counting words"
seo_description: "BLEU compares a machine translation with a human one by the word sequences they share. How the score is calculated, what it can’t see, and code in Python."
answer: "BLEU is a score for machine translation from 0 to 100. A program compares the translation with one made by a person and counts how many words and runs of two, three and four words are the same in both. The more there are, the higher the score. BLEU is quick and gives the same result every time, so translation systems have been compared by it since 2002. It doesn’t understand meaning, so a good translation in other words gets few points."
draw:
  label: "BLEU of three translations of one sentence. The same words 100, Monday in place of Friday 81, other words with the same meaning 0."
  rows:
    - { name: "same words", width: 100, text: "100" }
    - { name: "wrong day", width: 81, text: "81" }
    - { name: "synonyms", width: 0, text: "0", rest: true }
  note: "The score of three translations of one sentence about a doctor. In the second the day of the week is wrong, and it gets 81 points. In the third the meaning is right but some words are different, and it gets 0."
lessons:
  - url: /blog/2026/transformers-from-scratch-04-evaluation/
    why: "BLEU written from scratch and checked against the standard program"
sources:
  - "Papineni, K., Roukos, S., Ward, T., & Zhu, W.-J. (2002). [BLEU: a method for automatic evaluation of machine translation](https://aclanthology.org/P02-1040/). ACL."
  - "Kocmi, T., Federmann, C., Grundkiewicz, R., et al. (2021). [To ship or not to ship: an extensive evaluation of automatic metrics for machine translation](https://aclanthology.org/2021.wmt-1.57/). WMT."
near: [chrf, comet, paired-bootstrap, perplexity]
og_image: https://modelsofmind.com/assets/img/glossary/card-bleu.png
og_image_alt: "BLEU score, how a translation is marked by counting words"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How BLEU is calculated

There are two texts, the translation we are checking and a reference, that is, a translation made by a person.

1. Take all the single words of the translation and count what share of them is in the reference. A repeated word counts no more times than it occurs in the reference.
2. Do the same with runs of two words standing next to each other, then three, then four.
3. Combine the four shares into one number.
4. If the translation is shorter than the reference, lower the score. Otherwise it would pay to translate only the easy words.

$$\text{BLEU} = 100 \cdot B \cdot \sqrt[4]{p_1\, p_2\, p_3\, p_4}$$

Here $$p_1$$ is the share of single words that matched, $$p_2$$ of runs of two, and so on to four. The four shares are multiplied, and the fourth root brings the product back to the scale of one share. $$B$$ is the penalty for a short translation, it is 1 when the length is enough. If even one share is zero, this formula gives zero for the whole score. For a single sentence, ready-made programs replace the zero with a small number, so their score is higher. The third translation in the example below would get about 25.

## Four translations of one sentence

```python
import math
from collections import Counter

def runs(words, n):                                       # all runs of n words
    return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))

def bleu(translation, reference):
    t, r = translation.lower().split(), reference.lower().split()
    shares = []
    for n in (1, 2, 3, 4):
        mine, theirs = runs(t, n), runs(r, n)
        shares.append(sum((mine & theirs).values()) / max(1, sum(mine.values())))
    short = min(1, math.exp(1 - len(r) / len(t)))         # a penalty if the translation is too short
    score = short * math.prod(shares) ** 0.25
    return 100 * score, " ".join(f"{s:4.0%}" for s in shares)

reference = "the doctor asked the patient to come back on friday morning"
for text in ("the doctor asked the patient to come back on friday morning",
             "the doctor asked the patient to come back on monday morning",
             "the physician told the patient to return on friday morning",
             "on friday morning the doctor asked the patient to come back"):
    score, shares = bleu(text, reference)
    print(f"BLEU {score:5.1f}   runs of 1–4: {shares}   {text}")
```

<pre class="gl-out gl-told" markdown="0"><code>BLEU 100.0   runs of 1–4: 100% 100% 100% 100%   the doctor asked the patient to come back on friday morning
BLEU  80.7   runs of 1–4:  91%  80%  78%  75%   the doctor asked the patient to come back on monday morning
BLEU   0.0   runs of 1–4:  70%  44%  25%   0%   the physician told the patient to return on friday morning
BLEU  81.3   runs of 1–4: 100%  90%  78%  62%   on friday morning the doctor asked the patient to come back</code></pre>

The four percentages in the output are the shares for runs of one, two, three and four words.

The first text is the same as the reference, 100 points. In the second Friday has become Monday. The patient will come on the wrong day, but only one word of eleven differs, so there are 80.7 points.

In the third text the meaning is right. The *physician* told the patient to *return*. But there is no run of four words that is in the reference too, the last share is zero, and so is the score. The fourth means the same and only the order of the words has changed, but the score is almost the same as for the mistake with the day, 81.3.

## How to read a BLEU score

BLEU was made for a whole set of sentences, hundreds or thousands at once. The matches of all the sentences are added up first, and the score is calculated after that. On one sentence it says little, as the example showed.

Two systems may be compared only on the same texts, with the same references and the same way of cutting text into words. For this there is a standard program, sacreBLEU. A score of 35 in one paper and 35 in another may mean different quality.

A score of 100 is not to be expected either. Even a second human translator rarely gets it, because the same thought can be said in different ways.

## What to use

In 2021 Tom Kocmi and colleagues compared metrics with the marks of people on thousands of pairs of translation systems. BLEU agreed with people less often than the others, and the authors advise against using it at all.

| What you need | Which metric to use |
|---|---|
| to compare systems by meaning | [COMET](/glossary/comet/) |
| to score a language where words have many endings | [chrF](/glossary/chrf/) |
| to compare with old papers | BLEU from sacreBLEU |
