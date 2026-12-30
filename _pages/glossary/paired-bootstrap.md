---
layout: term
permalink: /glossary/paired-bootstrap/
term: paired-bootstrap
title: "Paired bootstrap"
aka: "Bootstrap resampling, paired bootstrap test"
seo_title: "Paired bootstrap, is one model really better"
seo_description: "The paired bootstrap checks whether the difference between two models may be chance. How it works, how to read the interval, and an example in NumPy."
answer: "The paired bootstrap is a way to check whether one model is really better than another or was only lucky with the questions of the test. From the test one has, a computer makes thousands of new ones by drawing questions from it at random, so that some come twice and some not at all. On each of them both models are compared. If the first one wins almost always, the difference can be trusted. If it sometimes wins and sometimes loses, the models are almost equal or there are too few questions."
draw:
  label: "In what share of the redrawn tests model A was better than model B. With 100 questions 64%, with 1,000 and 10,000 questions 100%."
  rows:
    - { name: "100 questions", width: 64, text: "64%", rest: true }
    - { name: "1,000", width: 100, text: "100%" }
    - { name: "10,000", width: 100, text: "100%" }
  note: "How often model A turned out better than model B in 2,000 redrawn tests. With a hundred questions nothing can be said for certain, though A is ahead by two points."
lessons:
  - url: /blog/2026/transformers-from-scratch-04-evaluation/
    why: "The bootstrap for three metrics and three translation systems"
sources:
  - "Efron, B. (1979). [Bootstrap methods: another look at the jackknife](https://doi.org/10.1214/aos/1176344552). The Annals of Statistics, 7(1), 1–26."
  - "Koehn, P. (2004). [Statistical significance tests for machine translation evaluation](https://aclanthology.org/W04-3250/). EMNLP."
near: [bleu, comet, ablation, data-leakage]
og_image: https://modelsofmind.com/assets/img/glossary/card-paired-bootstrap.png
og_image_alt: "Paired bootstrap, is one model really better"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Why one test may not be enough

Two models were given the same hundred questions. One answered 72 correctly, the other 70. Is the first one better? With another hundred questions the numbers would be a little different, and the second might come out ahead.

One could collect new tests many times and look at how often the first wins. But a good test is expensive, and usually there is only one.

## How the bootstrap helps

In 1979 the statistician Bradley Efron suggested taking new tests from the one there is.

1. Write each question of the test on a card.
2. Draw a card at random, note its question and put it back. Do this as many times as there are questions. This gives a new test of the same size, which we will call a draw. Some questions appear in it two or three times and some not at all.
3. Count the result of both models on it and write down the difference.
4. Repeat a thousand times or more.

The word *paired* means that both models are compared on the same questions. If there are many hard questions in a draw, it is worse for both, and this doesn’t spoil the difference.

## How many questions are enough

Let us make up two models. On all possible questions the first one answers 74% rightly and the second about 70%. We look at what can be seen on tests of different sizes.

```python
import numpy as np

rng = np.random.default_rng(0)

def answers(n):                            # which of the n test questions each model answered correctly
    hard = rng.normal(size=n)              # some questions are harder for both
    a = hard + rng.normal(0, 0.5, n) < 0.72
    b = hard + rng.normal(0, 0.5, n) < 0.60
    return a, b

for n in (100, 1000, 10_000):
    a, b = answers(n)
    draws = rng.integers(0, n, (2000, n))                  # 2,000 new tests made of the same questions
    gains = a[draws].mean(1) - b[draws].mean(1)
    low, high = np.percentile(gains, [2.5, 97.5])
    print(f"{n:6} questions   A {a.mean():.1%}   B {b.mean():.1%}   difference from {low:+.1%} to {high:+.1%}   A wins in {(gains > 0).mean():.0%}")
```

<pre class="gl-out gl-told" markdown="0"><code>   100 questions   A 72.0%   B 70.0%   difference from -6.0% to +10.0%   A wins in 64%
  1000 questions   A 73.0%   B 68.7%   difference from +1.9% to +6.7%   A wins in 100%
 10000 questions   A 74.6%   B 70.6%   difference from +3.2% to +4.8%   A wins in 100%</code></pre>

After the results of both models comes the range in which the difference lay in 95% of the draws. It is called a confidence interval. At the end of the line is the share of the draws in which A was better (*A wins in*).

With 100 questions the difference is from −6 to +10 points. Zero is inside this range, that is, the models may well be equal. With 1,000 questions it is from 1.9 to 6.7, and A won in all the draws. With 10,000 questions the range has narrowed to 3.2–4.8.

## How to read the result

- **The interval doesn’t contain zero.** The difference is unlikely to be chance.
- **The interval contains zero.** This test can’t tell which model is better. It doesn’t mean they are equal.
- **The interval doesn’t contain zero, but the difference is tiny, like 0.1–0.2 points.** It is probably real, but decide whether it matters to you.

The bootstrap checks only the luck with the questions. If the test itself is bad, for example its questions got into the training data, no number of draws will correct this. This is called [data leakage](/glossary/data-leakage/).

In 2004 Philipp Koehn applied this method to machine translation, and since then it has been used to compare systems by [BLEU](/glossary/bleu/) and other metrics.
