---
layout: term
permalink: /glossary/calibration/
term: calibration
title: "Calibration"
aka: "Reliability of forecasts, well-calibrated probabilities"
seo_title: "Calibration, when 70 percent really means 70"
seo_description: "A forecaster is calibrated if out of everything they call 70% likely about 70% happens. How to check it, a Python example, and why neural networks are too sure."
answer: "Calibration is the agreement between how sure a forecaster is and how often they turn out to be right. If you take all the days for which the weather service promised rain with a chance of 70%, it should rain on about 70% of them. If it rains on 50%, the forecaster is too sure. If on 90%, too cautious. Calibration can’t be checked by a single forecast, you need dozens or hundreds of them. People, prediction markets and neural networks are checked in this way."
draw:
  label: "Two forecasters say 90 percent. For the careful one it happens in 90 percent of cases, for the one who is too sure in 70 percent."
  rows:
    - { name: "careful", width: 90, text: "90%" }
    - { name: "too sure", width: 70, text: "70%", rest: true }
  note: "Both forecasters say “90%”. The bars show how often it rained on such days. The careful one can be taken at their word, and the other’s 90% really means 70%. The numbers are from the program below."
lessons:
  - url: /blog/2026/polymarket-accuracy/
    why: "How the calibration of Polymarket was measured on thousands of markets"
sources:
  - "Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). [On calibration of modern neural networks](https://proceedings.mlr.press/v70/guo17a.html). ICML."
  - "Murphy, A. H. (1973). [A new vector partition of the probability score](https://doi.org/10.1175/1520-0450%281973%29012%3C0595%3AANVPOT%3E2.0.CO%3B2). Journal of Applied Meteorology, 12(4), 595–600."
near: [brier-score, prediction-market, longshot-bias, softmax]
og_image: https://modelsofmind.com/assets/img/glossary/card-calibration.png
og_image_alt: "Calibration, when 70 percent really means 70"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How to check it

You need a list of forecasts and what happened. Put all the forecasts with the same number into one pile, count in each pile how often the event happened, and compare.

In the program below there are 20,000 days, and each has its own chance of rain. Three forecasters talk about them.

```python
import random

random.seed(1)
days = [random.choice([0.1, 0.3, 0.5, 0.7, 0.9]) for _ in range(20000)]   # the real chance of rain on each day
rain = [random.random() < chance for chance in days]

def bold(chance):                                            # knows the same but is too sure of itself
    return {0.1: 0.01, 0.3: 0.1, 0.5: 0.5, 0.7: 0.9, 0.9: 0.99}[chance]

def table(name, forecasts):
    print(name)
    for said in sorted(set(forecasts)):
        cases = [r for f, r in zip(forecasts, rain) if f == said]
        print(f"  said {said:4.0%}  it rained {sum(cases) / len(cases):4.0%}")

table("careful", days)
table("too sure", [bold(d) for d in days])
table("always the same", [0.5] * len(days))
```

<pre class="gl-out" markdown="0"><code>careful
  said  10%  it rained  10%
  said  30%  it rained  29%
  said  50%  it rained  48%
  said  70%  it rained  70%
  said  90%  it rained  90%
too sure
  said   1%  it rained  10%
  said  10%  it rained  29%
  said  50%  it rained  48%
  said  90%  it rained  70%
  said  99%  it rained  90%
always the same
  said  50%  it rained  49%</code></pre>

Each line says which chance was named (*said*) and on what share of such days it rained (*it rained*).

- **The careful one** (*careful*) names the true chance. Both columns nearly coincide.
- **The one who is too sure** (*too sure*) knows just as much, but exaggerates. Instead of 70% they say 90%, and instead of 10% they say 1%. They promised rain almost certainly, 99%, and on one day out of ten it stayed dry.
- **The third always says the same thing** (*always the same*), 50%, and this is roughly how often it rains.

## Being calibrated isn’t enough

Look at the third forecaster. The calibration is excellent, and the forecast is useless, because it doesn’t help to choose a day for a walk. A good forecaster must also tell the days apart, that is, name large numbers before rain and small ones before dry weather.

Both qualities are taken into account by the [Brier score](/glossary/brier-score/). It gets worse both from false confidence and from the habit of always naming numbers close to 50%.

## How well calibrated people are

Weather forecasters are among the best calibrated, since every day they learn whether they were right. Where the answer comes late or doesn’t come at all, people are usually too sure of themselves. When they say in experiments that they are “99% sure” of an answer to a difficult question, they are wrong much more often than once in a hundred.

This can be practised. Write down your forecasts with a number, for example “the parcel will come by Friday, 80%”, and after a few months look at how many of your 80% forecasts came true, and do the same for every other number.

## How well calibrated neural networks are

A neural network that recognises pictures gives a probability together with the answer, “cat, 97%”. In 2017 researchers showed that modern networks are often too sure. Of the answers given with a confidence of 97%, noticeably fewer than 97% may be correct.

This is dangerous where a decision depends on the number, for example whether to show an X-ray to a doctor. A simple cure is called *temperature scaling*. The network first gives every answer a score and then turns the scores into probabilities. Before this step all the scores are divided by the same number, greater than one. The answers stay the same, and the confidence decreases. How this works is shown on the page about [softmax](/glossary/softmax/).

For language models it is harder. The model gives the probability of the next word, and this doesn’t directly tell us how likely the whole statement is to be true, and the words “I am absolutely sure” in the answer may mean nothing.
