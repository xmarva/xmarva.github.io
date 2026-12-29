---
layout: term
permalink: /glossary/brier-score/
term: brier-score
title: Brier score
aka: Mean squared error of a forecast
seo_title: Brier score, how to measure the accuracy of a forecast
seo_description: "What a Brier score is, why it squares the miss and why it beats counting correct guesses. The formula, a Python example and six claims to test yourself on."
answer: The Brier score is the average squared miss of a forecast given as a probability. A confident hit scores zero, a confident mistake scores one, and an eternal “fifty-fifty” costs 0.25.
play:
  claims:
    - { right: true, text: A human brain runs on about twenty watts., why: "Like a dim light bulb. It is 2% of the body’s weight and burns 20% of its energy." }
    - { right: false, text: The prisoner’s dilemma was invented by John Nash., why: "It was invented by Merrill Flood and Melvin Dresher, and Albert Tucker added the prisoners." }
    - { right: false, text: "Given a recording of complete silence, the speech recognition model Whisper writes nothing.", why: "It writes “Thank you.”, subtitle credits or something about music." }
    - { right: true, text: "The strategy “tit for tat” won a tournament of the prisoner’s dilemma without ever outscoring an opponent.", why: "In a single match it can’t get more than its partner, but it gets on with everybody." }
    - { right: false, text: The first model of a computing neuron dates from the 1980s., why: "Warren McCulloch and Walter Pitts described it in 1943." }
    - { right: true, text: Most philosophers in a survey agreed that it is a real problem to explain why the work of the brain feels like something from the inside., why: "62% said so, and 30% disagreed." }
  start: "Move the slider. 100% means “certainly true”, 0% means “certainly false”."
  sure: "I believe it"
  round: "{n} of {all}"
  answer: Check
  next: Next
  again: Start again
  right: True.
  wrong: False.
  score: Your score
  better: You beat someone who always says 50%, they would have scored 0.25.
  worse: Someone who always says 50% would have done no worse, with 0.25.
  note: The side of the red square is your miss, and its area goes into the score. All six claims come from articles of this blog.
lessons:
  - url: /blog/2026/polymarket-accuracy/
    why: "Can you trust Polymarket’s prices? A check on thousands of markets"
sources:
  - "Brier, G. W. (1950). [Verification of forecasts expressed in terms of probability](https://journals.ametsoc.org/view/journals/mwre/78/1/1520-0493_1950_078_0001_vofeit_2_0_co_2.xml). *Monthly Weather Review*, 78(1), 1–3."
  - "Murphy, A. H. (1973). [A new vector partition of the probability score](https://doi.org/10.1175/1520-0450%281973%29012%3C0595%3AANVPOT%3E2.0.CO%3B2). *Journal of Applied Meteorology*, 12(4), 595–600."
near: [calibration, prediction-market, longshot-bias, cross-entropy]
og_image: https://modelsofmind.com/assets/img/glossary/card-brier-score.png
og_image_alt: Brier score, how to measure the accuracy of a forecast
last_modified_at: 2026-12-29
---

{% include glossary/brier-score.liquid %}

## The formula

$$\text{BS} = \frac{1}{N} \sum_{i=1}^{N} (p_i - y_i)^2$$

Here $$N$$ is the number of forecasts, $$p_i$$ is the probability you named in forecast number $$i$$, and $$y_i$$ is one if the event happened and zero if it didn’t. You promised rain with a probability of 70%, and it rained? You missed by 0.3, and 0.09 goes into the score. It stayed dry? You missed by 0.7, and the score takes 0.49.

```python
def brier(forecasts, happened):
    return sum((p - y) ** 2 for p, y in zip(forecasts, happened)) / len(forecasts)

rain = [1, 0, 0, 1, 1]                                # five days, 1 is rain
print(f"{brier([0.9, 0.2, 0.1, 0.8, 0.6], rain):.3f}")  # a careful forecaster
print(f"{brier([1.0, 0.0, 1.0, 1.0, 1.0], rain):.3f}")  # a bold one, wrong once
print(f"{brier([0.5] * 5, rain):.3f}")                 # a coin
```

<pre class="gl-out" markdown="0"><code>0.052
0.200
0.250</code></pre>

The careful forecaster got 0.052. The one who only ever said “certainly yes” and “certainly no” and was wrong once got 0.2. The one who said 50% every day got 0.25.

## Why the miss is squared

Because then it doesn’t pay to pretend. Suppose it really rains on seven days out of ten. Here is the average for someone who names the same number every day.

| Named | Average score |
|---|---|
| 50% | 0.25 |
| 70% | 0.21 |
| 90% | 0.25 |
| 100% | 0.30 |

The best score goes to whoever named the true probability. Without the square, counting the miss alone, the winner would be the one who always says 100%.

## What it is made of

In 1973 Allan Murphy showed that the score is made up of three parts. Calibration asks whether seven out of ten forecasts of 70% come true. Resolution asks whether the forecaster dares to move away from the average frequency, for example to say 90% where it usually rains on half of the days. The third part belongs to the questions themselves, since the weather is easier to predict in a desert.

## Who was Brier

Glenn Brier worked at the US Weather Bureau, and in 1950 he was looking for a way to check forecasters who give rain in per cent. He counted the error twice, once for rain and once for dry weather, and added the two, so his number is twice ours and goes up to two. Today his measure is used to check prediction markets, where people bet money on future events and the price of a bet is read as a probability. On one of them, [Polymarket](/blog/2026/polymarket-accuracy/), the prices a week before the outcome score 0.079.
