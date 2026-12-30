---
layout: term
permalink: /glossary/law-of-large-numbers/
term: law-of-large-numbers
title: "Law of large numbers"
aka: "LLN"
seo_title: "The law of large numbers, seen on a million coin tosses"
seo_description: "The law of large numbers says that a mean settles down as cases pile up. A million tosses in Python, a prisoner with a coin, and the gambler’s mistake."
answer: "The law of large numbers says that the mean of many independent trials comes closer and closer to the expected value. After ten tosses of a coin there may be seven heads, after a million the share is almost exactly one half. Insurance, opinion polls and the training of models rest on this. The law doesn’t promise that luck will be evened out soon, and it knows nothing about the next toss."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Why a few random examples can stand for all the data"
sources:
  - "Diaconis, P., & Skyrms, B. (2017). [Ten great ideas about chance](https://press.princeton.edu/books/hardcover/9780691174167/ten-great-ideas-about-chance). Princeton University Press."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [expected-value, central-limit-theorem, monte-carlo, stochastic-gradient-descent]
og_image: https://modelsofmind.com/assets/img/glossary/card-law-of-large-numbers.png
og_image_alt: "The law of large numbers, seen on a million coin tosses"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/law-of-large-numbers.liquid %}

## Ten thousand tosses in captivity

In 1940 the British mathematician John Kerrich was visiting relatives in Denmark when German troops occupied the country. He was interned in a camp, and with a fellow prisoner he used the time to toss a coin 10,000 times. Heads came up 5,067 times, a share of 50.67%.

A computer does the same in a moment.

```python
import random

random.seed(4)
heads = 0
for toss in range(1, 1_000_001):
    heads += random.random() < 0.5
    if toss in (10, 100, 10_000, 1_000_000):
        print(f"tosses {toss:>9,}   share of heads {heads / toss:.4f}   heads minus tails {2 * heads - toss:6}")
```

<pre class="gl-out" markdown="0"><code>tosses        10   share of heads 0.7000   heads minus tails      4
tosses       100   share of heads 0.5400   heads minus tails      8
tosses    10,000   share of heads 0.5051   heads minus tails    102
tosses 1,000,000   share of heads 0.5002   heads minus tails    486</code></pre>

After ten tosses the share is 70%, after a hundred 54%, after a million 50.02%. Single tosses remain completely unpredictable, and yet their mean becomes almost a certainty.

## What the law doesn’t say

Look at the last column, heads minus tails. The difference isn’t shrinking. It has grown from 4 to 486. The share comes closer to one half only because the difference grows much more slowly than the number of tosses.

This is where a gambler makes a mistake. After five reds in a row at roulette it seems that black is due. But the wheel has no memory. The early streak isn’t corrected later, it simply dissolves in a huge number of other spins.

## How fast it goes

The error of the mean falls as the square root of the number of trials. To make an estimate twice as exact, four times as many trials are needed, and for ten times a hundred times as many. That is why polls usually ask about a thousand people. This gives an error of around 3 percentage points, and to get 1 point one would have to ask nine times more.

Jacob Bernoulli gave the first proof, for trials with two outcomes. It was published in 1713, after his death. For the law to work, the trials have to be independent and the mean has to exist. If rare values are so huge that a single one outweighs all the others, the mean may never settle.

## Where it is needed in machine learning

**Training in portions.** The [gradient](/glossary/gradient/) says which way to change the weights. On a few hundred random examples it is almost the same as on all the data, so a network can learn in quick steps.

**Tests.** The share of right answers on 100 questions can be off by 10 points because of chance. On 10,000 questions the error is ten times smaller.

**Calculations by chance.** [Monte Carlo](/glossary/monte-carlo/) methods find areas, probabilities and prices by trying random cases and averaging them.
