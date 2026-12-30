---
layout: term
permalink: /glossary/longshot-bias/
term: longshot-bias
title: "Favourite–longshot bias"
aka: "Longshot bias, favorite–longshot bias"
seo_title: "Favourite–longshot bias in betting, with numbers"
seo_description: "People overpay for unlikely winners and underpay for favourites. What it costs at the races and on Polymarket, why it happens, and a small model in Python."
answer: "The favourite–longshot bias is the habit of paying too much for unlikely winnings. At the races people willingly bet on a horse that almost never comes first, because it promises a hundred times the money. So much money is staked on such horses, called *longshots*, that a win has to be shared among many and pays less than it should. That is why these bets lose much more than bets on the favourite, the horse with the best chances. The effect was noticed in 1949 and has since been found in many kinds of betting and on prediction markets. It is small when the chances are middling and strong when they are very low."
draw:
  label: "How much comes back on average from 100 coins staked. A horse that wins 40 percent of races 107, 15 percent 102, 5 percent 87, 1 percent 47."
  rows:
    - { name: "wins 40%", width: 100, text: "107" }
    - { name: "wins 15%", width: 95, text: "102" }
    - { name: "wins 5%", width: 81, text: "87", rest: true }
    - { name: "wins 1%", width: 44, text: "47", rest: true }
  note: "How much comes back on average from 100 coins staked on a horse, if one coin in ten is put on at random. The rarer the horse wins, the worse the bet. The numbers are from the model below."
lessons:
  - url: /blog/2026/polymarket-accuracy/
    why: "How this bias looks on Polymarket and why it is hard to profit from"
sources:
  - "Griffith, R. M. (1949). [Odds adjustments by American horse-race bettors](https://doi.org/10.2307/1418469). American Journal of Psychology, 62(2), 290–294."
  - "Snowberg, E., & Wolfers, J. (2010). [Explaining the favorite–long shot bias: is it risk-love or misperceptions?](https://doi.org/10.1086/655844) Journal of Political Economy, 118(4), 723–746."
near: [prediction-market, calibration, brier-score, reward-prediction-error]
og_image: https://modelsofmind.com/assets/img/glossary/card-longshot-bias.png
og_image_alt: "Favourite–longshot bias in betting, with numbers"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What it looks like

In the United States researchers collected the results of more than six million starts of horses in races. Bets on the favourites lost 5.5% of the money on average. For comparison, bets on horses picked at random lost about 23%, since the organisers keep part of the money. Bets on horses that promised a hundred coins or more for every coin staked lost about 61%.

The same thing was found on Polymarket, an exchange where people bet on events. A share there pays 100 cents if the event happens and nothing if it doesn’t, so a fair price of 3 cents means a chance of 3%. For [an article of this blog](/blog/2026/polymarket-accuracy/) prices a week before the end were compared with the outcomes. Shares at 2 to 5 cents won in 2.1% of cases, although they cost 3.2 cents on average. They were too expensive by about a half. Shares at 95 to 98 cents won a little more often than their price promised.

## Where it can come from

The simplest explanation is that some people bet without counting the chances. They like the name of the horse, or they want a story to tell. The model below shows that even a few such people are enough.

Eight horses run. Nine coins out of ten are staked by those who know the real chances, and they spread the money according to them. One coin in ten falls on any horse at random. In this model the organisers keep nothing, and all the money staked is divided among those who guessed the winner.

```python
chances = [0.40, 0.25, 0.15, 0.10, 0.05, 0.03, 0.01, 0.01]   # how often each of eight horses really wins

print("wins   share of bets  back from 100")
for chance in (0.40, 0.15, 0.05, 0.01):
    share = 0.9 * chance + 0.1 / len(chances)                # one coin in ten is put on a horse at random
    back = 100 * chance / share                              # all the money staked is divided among the winners
    print(f"{chance:4.0%}  {share:14.1%}  {back:13.0f}")
```

<pre class="gl-out" markdown="0"><code>wins   share of bets  back from 100
 40%           37.3%            107
 15%           14.8%            102
  5%            5.8%             87
  1%            2.2%             47</code></pre>

On the left is how often the horse really wins (*wins*). Then comes its share of all the money staked (*share of bets*), and then how much comes back on average from 100 coins (*back from 100*).

The random coins are almost unnoticeable for a favourite. It wins 40% of races and gets 37.3% of the money, so 107 coins come back. But for a horse that wins once in a hundred races they make up more than half of what is staked on it. It gets 2.2% of the money instead of 1%, and only 47 coins out of 100 come back.

## Other explanations

- **Small chances seem larger than they are.** The difference between 1% and 2% is hard to feel, and the thought of a big win is easy to imagine. In 2010 two economists tested several explanations on American races from 1992 to 2001, and this one agreed with the data best.
- **People pay for the thrill.** A ticket is bought for the sake of hope, as in a lottery.
- **It isn’t profitable to correct the price.** To make money from an overpriced 3-cent share, you have to buy the opposite one, “it won’t happen”, for 97 cents. You risk 97 cents to gain three, and you also have to wait.

## Can you make money from it

It seems enough to bet on favourites. In practice it hardly works. On Polymarket the advantage was about one per cent, and the gap between the buying and selling prices took more than that, even before fees. And one rare failure of a favourite takes away the gain of dozens of successful bets. This isn’t advice to bet.

It is more useful to remember the bias when reading forecasts. If a [prediction market](/glossary/prediction-market/) gives an event 3%, the real chance is probably even lower. In other words, the lowest prices have an error of [calibration](/glossary/calibration/), and it is large compared with the price itself.
