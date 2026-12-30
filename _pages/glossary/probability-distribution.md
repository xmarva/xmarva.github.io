---
layout: term
permalink: /glossary/probability-distribution/
term: probability-distribution
title: "Probability distribution"
aka: "Distribution, probability density"
seo_title: "What a probability distribution is, from dice to tokens"
seo_description: "A probability distribution lists everything that can happen and how often to expect it. Two dice in Python, smooth densities, and how a language model uses one."
answer: "A probability distribution is a list of everything that can happen, with a chance for each outcome. All the chances together make 1. For one die the list is short, six numbers with equal chances. For the height of a person it is a smooth curve. A language model gives such a list at every step, with a chance for every token it knows, that is, a word or a piece of a word. The next word is drawn from this list."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "How a model draws the next word from a distribution"
sources:
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [conditional-probability, normal-distribution, entropy, softmax]
og_image: https://modelsofmind.com/assets/img/glossary/card-probability-distribution.png
og_image_alt: "What a probability distribution is, from dice to tokens"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/probability-distribution.liquid %}

## Two dice

Throw two dice and add up the points. Every sum from 2 to 12 is possible, but some of them come up much more often than others. To see why, let us count in how many ways each of them can be made.

```python
from collections import Counter
import random

ways = Counter(a + b for a in range(1, 7) for b in range(1, 7))      # two dice, 36 pairs
for total in (2, 4, 7, 12):
    print(f"sum {total:2}   ways {ways[total]}   chance {ways[total] / 36:.3f}")
print("all chances together", sum(ways.values()) / 36)

random.seed(0)
throws = Counter(random.randint(1, 6) + random.randint(1, 6) for _ in range(100_000))
print("share of sevens in 100,000 throws", throws[7] / 100_000)
```

<pre class="gl-out" markdown="0"><code>sum  2   ways 1   chance 0.028
sum  4   ways 3   chance 0.083
sum  7   ways 6   chance 0.167
sum 12   ways 1   chance 0.028
all chances together 1.0
share of sevens in 100,000 throws 0.17036</code></pre>

A sum of 2 needs a one on both dice, and there is only one way. A sum of 7 can be made in six ways, 1 and 6, 2 and 5, 3 and 4 and the same three the other way round. There are 36 pairs in all, so the chance of a seven is 6 out of 36, or 0.167.

The last line is a check. Of 100,000 throws 17% gave a seven, almost what the count promised.

Knowing the whole list, one can answer any question about these dice. How often will there be more than 9? Add up the chances of 10, 11 and 12 and get one sixth.

## When there are too many outcomes to list

A person’s height can be 171.3 cm or 171.34 or 171.342. There can be any number of digits after the point, so the chance of hitting one exact value is zero. So for such quantities people speak of a stretch, for example from 170 to 172 cm, and draw a curve called a density. The chance is the area under the curve above that stretch. The area under the whole curve is 1.

The best known density has the shape of a bell and is called the [normal distribution](/glossary/normal-distribution/).

## What a language model does with it

After every token a language model computes a number for each entry of its vocabulary, and [softmax](/glossary/softmax/) turns these numbers into a distribution. “The cat sat on the” may give 40% to “mat”, 12% to “floor” and a tiny chance to thousands of other words.

Then one word has to be chosen. One can always take the most likely one, and this is [greedy decoding](/glossary/greedy-decoding/). Or one can throw a loaded die on which the side of each word is as large as its chance. This is called sampling, and it is why the same question gets different answers.

Image generators work with a distribution too, though nobody can write it down. They learn to draw from the enormous distribution of all possible pictures the ones that look like real photos.

## How to compare two distributions

The [entropy](/glossary/entropy/) of a distribution tells how unpredictable it is. The [KL divergence](/glossary/kl-divergence/) tells how far one distribution is from another. The training of language models is based on this. The distribution of the model is brought closer and closer to the one found in real texts.
