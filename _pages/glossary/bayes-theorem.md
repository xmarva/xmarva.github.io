---
layout: term
permalink: /glossary/bayes-theorem/
term: bayes-theorem
title: "Bayes’ theorem"
aka: "Bayes’ rule, Bayesian updating"
seo_title: "Bayes’ theorem, or how to change your mind by numbers"
seo_description: "Bayes’ theorem says how much to change your mind when new evidence comes. The search for a lost airliner in Python, the formula step by step, and its use in AI."
answer: "Bayes’ theorem says how to change your mind when new evidence comes. You start with how likely something seemed before, multiply it by how well it explains what you have just seen, and compare the result with the other explanations. In 2011 this rule helped to find an airliner lying on the bottom of the ocean. Spam filters, medical tests and some theories of the brain are built on it."
lessons:
  - url: /blog/2026/cognitive-science-03-bayesian-brain/
    why: "How the brain may weigh a guess against what it sees"
sources:
  - "Stone, L. D., Keller, C. M., Kratzke, T. M., & Strumpfer, J. P. (2014). [Search for the wreckage of Air France Flight AF 447](https://arxiv.org/abs/1405.4720). Statistical Science, 29(1), 69–80."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [prior, conditional-probability, bayesian-brain, maximum-likelihood]
og_image: https://modelsofmind.com/assets/img/glossary/card-bayes-theorem.png
og_image_alt: "Bayes’ theorem, or how to change your mind by numbers"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/bayes-theorem.liquid %}

## A plane on the bottom of the ocean

On 1 June 2009 an Air France airliner disappeared over the Atlantic between Rio de Janeiro and Paris. Floating pieces were soon found, but the main part lay somewhere at a depth of about four kilometres. The searches went on for almost two years and found nothing.

Then a group of statisticians drew a map of chances. Each square of the sea got a number that said how likely the wreck was to be there. They took into account where the plane had last reported its position, how such planes usually fall, and also where people had already looked in vain. The last thing is especially important, because an empty search is evidence too. In April 2011 a new search was planned with the help of this map, and the wreck was found within a week.

## The same thing with four squares

Let the sea be divided into four squares, and let us think at the start that square A is the most likely one. The sonar notices a wreck in 9 cases out of 10.

```python
# where does the wreck lie? chances for four squares of the sea before the search
chance = {"A": 0.50, "B": 0.25, "C": 0.15, "D": 0.10}
finds = 0.9                               # the sonar notices a wreck in 9 cases out of 10

for searched in ("A", "B"):
    seen = {s: 1 - finds if s == searched else 1.0 for s in chance}     # how likely is it to find nothing
    total = sum(chance[s] * seen[s] for s in chance)
    chance = {s: chance[s] * seen[s] / total for s in chance}
    print(f"nothing in {searched}  ", "   ".join(f"{s} {c:.0%}" for s, c in chance.items()))
```

<pre class="gl-out" markdown="0"><code>nothing in A   A 9%   B 45%   C 27%   D 18%
nothing in B   A 15%   B 8%   C 46%   D 31%</code></pre>

*Nothing in A* means that A was searched and nothing was found. If the wreck were in A, such an outcome would be rare, 1 in 10. If it is in another square, it is certain. So the chance of A is multiplied by 0.1, and the others by 1. After that all the numbers are divided by their sum, to make 100% again.

A has fallen from 50% to 9%, and B, C and D have grown, although nobody has searched there yet. After an empty search in B it is C’s turn.

## The formula

$$P(H \mid E) = \frac{P(E \mid H)\, P(H)}{P(E)}$$

Here $$H$$ is the guess, “the wreck is in A”, and $$E$$ is the evidence, “nothing was found in A”. $$P(H)$$ is how likely the guess was before, and it is called the [prior](/glossary/prior/). $$P(E \mid H)$$ says how likely such evidence is if the guess is true. $$P(E)$$ is the sum we divided by.

The formula turns a [conditional probability](/glossary/conditional-probability/) round. It is easy to say how often a sonar misses a wreck that is there. The theorem goes from this to what we want to know, where the wreck is.

## Why the starting point matters

A rare thing remains unlikely even after strong evidence. Suppose one person in a thousand has a certain disease, and the test is wrong in 5% of cases. Among a thousand people there will be about 50 false alarms and one true one. So a person with a positive test is ill with a chance of only about 2%.

## Where it is used

Spam filters of the early 2000s compared how often a word occurs in spam and in ordinary emails. In science, Bayesian statistics lets a researcher say how sure they are after an experiment.

Some neuroscientists think that perception works in the same way. The brain has expectations, and the senses correct them. This idea is called the [Bayesian brain](/glossary/bayesian-brain/).
