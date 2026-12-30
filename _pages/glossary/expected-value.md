---
layout: term
permalink: /glossary/expected-value/
term: expected-value
title: "Expected value"
aka: "Expectation, mean of a random variable"
seo_title: "Expected value, or what an uncertain thing is worth"
seo_description: "The expected value is the average result of something random repeated many times. Phone insurance in Python, why insurers earn, and its place in training."
answer: "The expected value is the average result you would get if something random were repeated very many times. To find it, each possible result is multiplied by its chance and the products are added up. It lets us put a price on an uncertain thing, such as insurance, a lottery ticket or a move in a game. In a single case the result can be quite different, and sometimes the expected value itself can never occur."
lessons:
  - url: /blog/2026/polymarket-accuracy/
    why: "How much a cheap contract on a prediction market loses on average"
sources:
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [law-of-large-numbers, variance, prediction-market, stochastic-gradient-descent]
og_image: https://modelsofmind.com/assets/img/glossary/card-expected-value.png
og_image_alt: "Expected value, or what an uncertain thing is worth"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/expected-value.liquid %}

## How much is insurance worth

A shop offers to insure your new phone for 60 a year. Out of a hundred phones about three get broken in a year, and a repair costs 800. Is it a good deal?

One customer either pays nothing for repairs or pays 800. But if we take very many customers and divide all their bills equally, each of them gets the expected value.

$$0.03 \cdot 800 + 0.97 \cdot 0 = 24$$

```python
import random

# a phone insurance: 60 a year, 3 phones out of 100 break, a repair costs 800
print("expected repair", 0.03 * 800 + 0.97 * 0)

random.seed(1)
def year(customers):
    return sum(800 for _ in range(customers) if random.random() < 0.03) / customers

for customers in (10, 1000, 1_000_000):
    print(f"customers {customers:>9,}   paid per customer {year(customers):6.2f}")
```

<pre class="gl-out" markdown="0"><code>expected repair 24.0
customers        10   paid per customer  80.00
customers     1,000   paid per customer  26.40
customers 1,000,000   paid per customer  23.99</code></pre>

The program lets phones break by chance. Among ten customers one was unlucky, and the mean came out at 80. Among a thousand it is 26.40, and among a million 23.99. The larger the group, the closer to 24. This is the [law of large numbers](/glossary/law-of-large-numbers/).

So on average the insurance returns 24 out of 60, and the rest goes to the company. The company has many customers, and for it the expected value is almost a certainty.

## Why people still buy insurance

You have one phone, and the company insures a million. If a bill for 800 would ruin your month, paying 60 to be calm may be reasonable. The expected value says nothing about how large the swings are. For this there is the [variance](/glossary/variance/).

The expected value may also be something that never happens. For a die it is 3.5, and there is no such side.

## Where it appears in machine learning

**The error of a model.** What we want to make small is the expected error on all the texts or pictures in the world. It can’t be computed, so the mean over the examples we have is taken in its place.

**Training on small portions.** The [gradient](/glossary/gradient/) says which way to change the weights. On a random portion of the data it is a little wrong each time, but its expected value is equal to the exact gradient. So the mistakes of different steps cancel out. This is why [stochastic gradient descent](/glossary/stochastic-gradient-descent/) works.

**Rewards.** A model that learns by trial and error gets different rewards for the same behaviour. It is trained to raise the expected reward, the average over many attempts.

**Dropout.** [Dropout](/glossary/dropout/) switches off random cells and makes the rest a little stronger, so that the expected value of the signal remains the same.
