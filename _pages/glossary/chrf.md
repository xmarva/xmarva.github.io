---
layout: term
permalink: /glossary/chrf/
term: chrf
title: "chrF"
aka: "chrF++, character n-gram F-score"
seo_title: "chrF, a translation score that counts letters"
seo_description: "chrF marks a machine translation by the pieces of words it shares with a human one. Why this suits German, Russian or Finnish, the formula and Python code."
answer: "chrF is a score for machine translation that compares it with a human translation by letters. A program takes all the pieces from one to six letters long and looks at how many of them are the same in both texts. If the right word has the wrong ending, chrF takes away only a little, while a count by words treats it as a complete miss. This is why it is used for languages where words change a lot, for example Russian, German, Finnish or Turkish."
draw:
  label: "The score of a German sentence with one wrong word ending. By letters 86, by words 65."
  rows:
    - { name: "by letters", width: 86, text: "86" }
    - { name: "by words", width: 65, text: "65", rest: true }
  note: "One German sentence in which a single letter of a verb is missing. A count by letters gives it 86 points of 100, and a count by whole words 65."
lessons:
  - url: /blog/2026/transformers-from-scratch-04-evaluation/
    why: "chrF and BLEU counted by hand on Russian words with different endings"
sources:
  - "Popović, M. (2015). [chrF: character n-gram F-score for automatic MT evaluation](https://aclanthology.org/W15-3049/). WMT."
near: [bleu, comet, f1, paired-bootstrap]
og_image: https://modelsofmind.com/assets/img/glossary/card-chrf.png
og_image_alt: "chrF, a translation score that counts letters"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Why count letters

In English a word has few forms, *cat* and *cats*. In Russian a noun has up to twelve, and in Finnish there are hundreds. If a model has chosen the right word but made a mistake in the ending, a count by whole words sees two different words. That is how [BLEU](/glossary/bleu/) works.

chrF was suggested by Maja Popović in 2015. It cuts a text into pieces of one, two, three and so on up to six letters. The German *untersucht* and *untersuchte*, “examines” and “examined”, share almost all the pieces, so they are counted as almost the same.

## The formula

$$\text{chrF} = \frac{(1 + \beta^2)\, P \, R}{\beta^2 P + R}$$

$$P$$ is the share of the translation’s pieces that are also in the reference, the human translation. $$R$$ is the share of the reference’s pieces that are in the translation. If something is left out in the translation, $$R$$ falls. The letter $$\beta$$ sets what matters more, and usually it is 2, so missing things cost more than extra ones. The result is multiplied by 100.

## Three translations into German

The reference is *der Arzt untersuchte die Kinder*, “the doctor examined the children”.

```python
from collections import Counter

def share(translation, reference, longest):
    precision = recall = 0
    for n in range(1, longest + 1):
        a = Counter(tuple(translation[i:i + n]) for i in range(len(translation) - n + 1))
        b = Counter(tuple(reference[i:i + n]) for i in range(len(reference) - n + 1))
        same = sum((a & b).values())
        precision += same / max(1, sum(a.values())) / longest
        recall += same / max(1, sum(b.values())) / longest
    return 100 * 5 * precision * recall / max(1e-9, 4 * precision + recall)      # recall counts twice as much

reference = "der Arzt untersuchte die Kinder"
for text in ("der Arzt untersucht die Kinder", "der Arzt untersuchte ein Kind", "der Zug hat Verspätung"):
    letters = share(text.replace(" ", ""), reference.replace(" ", ""), 6)
    words = share(text.split(), reference.split(), 2)
    print(f"by characters {letters:4.0f}   by words {words:4.0f}   {text}")
```

<pre class="gl-out" markdown="0"><code>by characters   86   by words   65   der Arzt untersucht die Kinder
by characters   72   by words   55   der Arzt untersuchte ein Kind
by characters   14   by words   10   der Zug hat Verspätung</code></pre>

The output gives the score by letters (*by characters*) and then the score by the same formula for single words and pairs of neighbouring words (*by words*). In the first translation one letter is missing, and “examined” has become “examines”. By letters it has 86 points, and by words 65, because one word out of five didn’t match and it spoiled the pairs with its neighbours too.

The second says “the doctor examined a child”. By letters it has 72. The third, “the train is late”, has nothing in common with the reference in meaning, but it still gets 14 points, because some letters and the word *der* coincide by chance. So a chrF of 14 doesn’t mean that 14% of the text is right.

## What chrF doesn’t see

chrF doesn’t understand meaning. A lost *not* reverses the meaning, but only a few points are taken off. In our lesson Russian sentences with the word for “not” removed got 84 on average, and correct translations in other words only 67.

In lesson four of our course we compared the marks of 15 translation systems with the marks of professional translators. chrF put 89 pairs of 105 in the same order as people did, BLEU 82, and [COMET](/glossary/comet/), a neural network, 93.

The variant chrF++ also counts whole words and pairs of neighbouring words. The program sacreBLEU can calculate both, and it is better to use this program, so that your numbers can be compared with other people’s.
