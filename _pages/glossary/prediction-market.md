---
layout: term
permalink: /glossary/prediction-market/
term: prediction-market
title: "Prediction market"
aka: "Event contracts, information market"
seo_title: "Prediction market, how a price becomes a forecast"
seo_description: "On a prediction market people trade shares in future events, and the price reads as a probability. How it works, how accurate it is, and where it goes wrong."
answer: "A prediction market is an exchange where people bet money on future events. For example, a share “the party will win the election” pays 100 cents if it wins and nothing if it doesn’t. If people buy it at 70 cents, the market gives victory a chance of about 70%. The price gathers what many people know, since anyone who thinks it is wrong can make money by betting against it. The best-known markets are Polymarket and Kalshi. They forecast rather well, but they make mistakes, and in some countries they are treated as gambling and forbidden."
draw:
  label: "By how many points a forecast misses on average. One opinion 14.7, the price after 50 traders 3.6, after 200 traders 2.7."
  rows:
    - { name: "one opinion", width: 100, text: "14.7", rest: true }
    - { name: "50 traders", width: 24, text: "3.6" }
    - { name: "200 traders", width: 18, text: "2.7" }
  note: "By how many percentage points a forecast of an invented event misses on average. The more traders have moved the price towards their own opinion, the closer it is to the truth. The numbers are from the program below."
lessons:
  - url: /blog/2026/polymarket-accuracy/
    why: "A check of Polymarket on thousands of markets, with charts and mistakes"
sources:
  - "Wolfers, J., & Zitzewitz, E. (2004). [Prediction markets](https://doi.org/10.1257/0895330041371321). Journal of Economic Perspectives, 18(2), 107–126."
  - "Arrow, K. J., Forsythe, R., Gorham, M., et al. (2008). [The promise of prediction markets](https://doi.org/10.1126/science.1157679). Science, 320(5878), 877–878."
near: [calibration, longshot-bias, brier-score, data-leakage]
og_image: https://modelsofmind.com/assets/img/glossary/card-prediction-market.png
og_image_alt: "Prediction market, how a price becomes a forecast"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Why the price looks like a probability

Suppose you are sure that the event will happen in 80 cases out of 100, and a share costs 70 cents. On average it will bring you 80 cents, so it pays to buy. Someone who thinks the chance is 60% will be glad to sell it to you. When many want to buy, the price goes up, and when many want to sell, it goes down, until there are as many buyers as sellers.

As a result the price stops somewhere between the opinions of the traders. This price may match nobody’s own forecast. It is a compromise in which those who staked more weigh more.

## Why many see better than one

The program below takes 3,000 invented events whose true chances we know. Suppose one of them has a chance of 40%. Each trader has their own opinion about it, and it isn’t accurate. One overestimates, another underestimates. The traders come one after another, and each moves the price a little towards their opinion.

```python
import random

random.seed(0)
def market(truth, traders):                                  # traders come one by one and move the price towards their opinion
    price, opinions = 0.5, []
    for _ in range(traders):
        opinion = min(0.99, max(0.01, random.gauss(truth, 0.2)))
        price += 0.05 * (opinion - price)
        opinions.append(opinion)
    return price, opinions

for traders in (10, 50, 200):
    misses = []
    for _ in range(3000):
        truth = random.uniform(0.1, 0.9)
        price, opinions = market(truth, traders)
        misses.append(abs(price - truth))
    print(f"{traders:3} traders: the price is off by {100 * sum(misses) / 3000:4.1f} points")
alone = [abs(market(t, 1)[1][0] - t) for t in [random.uniform(0.1, 0.9) for _ in range(3000)]]
print(f"one opinion alone is off by {100 * sum(alone) / 3000:4.1f} points")
```

<pre class="gl-out" markdown="0"><code> 10 traders: the price is off by 12.6 points
 50 traders: the price is off by  3.6 points
200 traders: the price is off by  2.7 points
one opinion alone is off by 14.7 points</code></pre>

Each line says by how many percentage points the price is wrong on average (*is off by*). If the true chance is 40% and the price says 45%, it is off by 5 points. At the beginning the price stands at 50%, and ten traders (*10 traders*) don’t have time to move it far, so it is off by 12.6. After fifty (*50 traders*) the price is off by 3.6 percentage points on average, while a single opinion (*one opinion alone*) is off by 14.7. Mistakes in different directions cancel each other out.

There is an important condition here. In the program everyone is wrong in their own way. If all the traders have read the same false news, their mistakes point in the same direction, and no number of traders will help.

## How accurate real markets are

For [an article of this blog](/blog/2026/polymarket-accuracy/) the prices of Polymarket were compared with what happened later. In 18,157 markets where there was real trading, the price a week before the end differed from the share of events that came true among markets with a similar price by 1.8 percentage points on average. This is a check of [calibration](/glossary/calibration/). It is also useful to look at the [Brier score](/glossary/brier-score/), which takes into account how bold the forecasts are.

One case proves nothing. If the market gave 80% and the event didn’t happen, it isn’t necessarily wrong, since this should happen one time in five.

## Where the price can’t be trusted

- **There is almost no trading.** The number on the screen may be left from a chance bet of a few dollars.
- **The event is very unlikely.** People pay more for shares in near-impossible events than those shares are worth. This is the [favourite–longshot bias](/glossary/longshot-bias/).
- **The end is far away.** The money is tied up for a long time, and few people want to correct a small error in the price.
- **Someone knows more or controls the outcome.** Someone who knows more moves the price towards the truth, and someone who controls the outcome can bend the event to fit their bet. Both win at the expense of everyone else.

## Where the idea comes from

People bet on elections long before the internet. In 1988 the University of Iowa opened a small market for research, where students and teachers traded shares in the candidates. In 2008 more than twenty scholars, most of them economists and some of them Nobel laureates, asked the American authorities in the journal *Science* to make it easier to run such markets, since their forecasts are useful to everyone.

This page explains how the market is built and isn’t advice to bet. Fees and the gap between the buying price and the selling price quickly eat up a small advantage.
