---
layout: term
permalink: /glossary/logit/
term: logit
title: "Logit"
aka: "Logits, log-odds, raw scores of a model"
seo_title: "What logits are and what a model does with them"
seo_description: "Logits are the raw scores a model gives before they become probabilities. Where the word comes from, odds in Python, and why everybody works with logits."
answer: "Logits are the raw scores that a model gives to every possible answer before they become probabilities. They can be any numbers, negative ones too. The higher the logit, the more likely the answer. A language model gives a logit to every word or piece of a word it knows, and then a function called softmax turns the logits into chances. In statistics a logit is the logarithm of the odds, and this is where the word comes from."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "What a model does with its raw scores when it chooses a word"
sources:
  - "Berkson, J. (1944). [Application of the logistic function to bio-assay](https://doi.org/10.2307/2280041). Journal of the American Statistical Association, 39(227), 357–365."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [softmax, logit-lens, sigmoid, nucleus-sampling]
og_image: https://modelsofmind.com/assets/img/glossary/card-logit.png
og_image_alt: "What logits are and what a model does with them"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/logit.liquid %}

## Scores before the chances

A language model has read “The capital of France is”. For each token it knows, that is, a word or a piece of a word, it computes one number. There are often more than a hundred thousand such tokens. “Paris” gets 9.1, “Lyon” 5.0, “London” 4.4. These are the logits. They don’t add up to anything, and a single logit says nothing by itself. Only the differences between them matter.

[Softmax](/glossary/softmax/) turns them into probabilities. If the same number is added to all the logits, the probabilities don’t change at all.

## Odds and their logarithm

The word was made up by the statistician Joseph Berkson in 1944, from “logistic unit”. In statistics a logit is another way of writing a probability.

First the odds are computed. This is how many times more often the event happens than doesn’t happen. A chance of 90% means 9 cases for and 1 against, so the odds are 9. Then the natural [logarithm](/glossary/logarithm/) is taken.

$$\text{logit}(p) = \ln \frac{p}{1 - p}$$

```python
import math

def logit(chance):
    return math.log(chance / (1 - chance))

for chance in (0.01, 0.1, 0.5, 0.9, 0.99, 0.999):
    print(f"chance {chance:<5}   odds {chance / (1 - chance):8.2f}   logit {logit(chance):5.2f}")

scores = {"Paris": 9.1, "Lyon": 5.0, "London": 4.4}
powers = {word: math.exp(score) for word, score in scores.items()}
total = sum(powers.values())
print({word: round(power / total, 3) for word, power in powers.items()})
```

<pre class="gl-out" markdown="0"><code>chance 0.01    odds     0.01   logit -4.60
chance 0.1     odds     0.11   logit -2.20
chance 0.5     odds     1.00   logit  0.00
chance 0.9     odds     9.00   logit  2.20
chance 0.99    odds    99.00   logit  4.60
chance 0.999   odds   999.00   logit  6.91
{'Paris': 0.975, 'Lyon': 0.016, 'London': 0.009}</code></pre>

For one half the logit is zero. For 10% and 90% it is −2.2 and 2.2, so the scale is symmetrical. It also has no ends. A probability can’t go above 1, but the logit of 99.9% is 6.9, and that isn’t the limit.

The function that goes back from a logit to a probability is the [sigmoid](/glossary/sigmoid/).

The last line of the output shows softmax for the three cities. The difference between Paris and Lyon is 4.1, and this makes Paris about 60 times more probable.

## Why work with logits

**They add up.** If one clue multiplies the odds by three and another by two, together they multiply them by six, and in logits the two are simply added. A model collects evidence for each word in the same way, layer by layer.

**They are exact.** Probabilities close to 0 and 1 are rounded by the computer, and the difference is lost. So programs compute the [cross-entropy](/glossary/cross-entropy/) directly from logits.

**They are easy to steer.** Before a word is chosen, the logits are divided by a number called the temperature, and the answers become bolder or more careful. If a word must not appear, its logit is replaced by minus infinity, and its probability becomes exactly zero. [Structured output](/glossary/structured-output/) works in this way, forbidding everything that would break the format.

There is also a way to look at logits in the middle of a model, before it has finished. It is called the [logit lens](/glossary/logit-lens/) and shows how the answer ripens from layer to layer.
