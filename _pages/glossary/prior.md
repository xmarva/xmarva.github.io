---
layout: term
permalink: /glossary/prior/
term: prior
title: "Prior"
aka: "Prior probability, prior belief, base rate"
seo_title: "Prior, what you believed before the evidence"
seo_description: "A prior is what you believed before you looked. Why the same rustle in the bushes means different things in a park and in a forest. Bayes’ rule and Python code."
answer: "A prior is how likely you thought something was before you received new evidence. New evidence changes this belief and doesn’t replace it. So the same sign may lead to different conclusions. A rustle in the bushes in a city park is almost certainly the wind, and in a forest where bears live it is worth being careful. The word is used in statistics, in medicine and in the science of perception, and Bayes’ rule tells how much to change your mind."
draw:
  label: "Probability of a bear after a rustle in the bushes. In a city park 0.02 percent, in a forest 14 percent, next to a den 94 percent."
  rows:
    - { name: "city park", width: 0.5, text: "0.02%", rest: true }
    - { name: "forest", width: 14, text: "14%" }
    - { name: "next to a den", width: 94, text: "94%" }
  note: "How likely it is that there is a bear in the bushes after one and the same rustle in three different places. The starting numbers are made up, and the results are calculated by Bayes’ rule."
lessons:
  - url: /blog/2026/cognitive-science-03-bayesian-brain/
    why: "Experiments in which expectation changes what people see"
sources:
  - "Knill, D. C., & Pouget, A. (2004). [The Bayesian brain: the role of uncertainty in neural coding and computation](https://doi.org/10.1016/j.tins.2004.10.007). Trends in Neurosciences, 27(12), 712–719."
near: [bayesian-brain, predictive-coding, calibration, surprisal]
og_image: https://modelsofmind.com/assets/img/glossary/card-prior.png
og_image_alt: "Prior, what you believed before the evidence"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## One rustle in three places

Suppose a bear, if there is one, rustles in 80% of cases, and the wind rustles the bushes in 5%. So a rustle is 16 times more likely with a bear than without one. What should one think after hearing it?

It depends on how common bears are here.

$$P(\text{bear} \mid \text{rustle}) = \frac{P(\text{rustle} \mid \text{bear}) \cdot P(\text{bear})}{P(\text{rustle})}$$

The letter $$P$$ stands for probability, and the vertical bar is read as “if”. $$P(\text{bear})$$ is the prior, how likely a bear was before the sound. $$P(\text{rustle} \mid \text{bear})$$ is how often a bear rustles, and $$P(\text{rustle})$$ is how often a rustle is heard at all, from a bear or from the wind. On the left is what we want, how likely a bear is now that the bushes have rustled.

```python
rustle_if_bear, rustle_if_wind = 0.80, 0.05             # how often the bushes rustle in each case

print("place          before    after")
for place, bears in (("city park", 1 / 100_000), ("forest", 1 / 100), ("next to a den", 1 / 2)):
    bear = bears * rustle_if_bear                       # there is a bear and it rustles
    wind = (1 - bears) * rustle_if_wind                 # there is no bear, but the bushes rustle anyway
    print(f"{place:13} {bears:7.3%}  {bear / (bear + wind):7.2%}")

belief = 1 / 100                                        # in the forest the bushes rustle again and again
for sound in range(1, 4):
    belief = belief * rustle_if_bear / (belief * rustle_if_bear + (1 - belief) * rustle_if_wind)
    print(f"forest, after sound {sound}: {belief:.0%}")
```

<pre class="gl-out" markdown="0"><code>place          before    after
city park      0.001%    0.02%
forest         1.000%   13.91%
next to a den 50.000%   94.12%
forest, after sound 1: 14%
forest, after sound 2: 72%
forest, after sound 3: 98%</code></pre>

In the park there was one chance in a hundred thousand, and it has become 0.02%, so there is almost certainly no bear. In the forest it was 1% and has become 14%. Next to a bear’s den it was 50% and has become 94%.

The last lines show that evidence adds up. In the forest after the third rustle in a row the belief grows from 1% to 98%. If there is a lot of evidence, it outweighs almost any prior.

This calculation has a weak point. It treats the sounds as independent of each other. But if the wind has risen, it will rustle three times in a row, and then the third sound adds almost nothing.

## Where people make mistakes

The most common mistake is to forget about the prior. Imagine a test for a rare illness that one person in a thousand has. The test finds all the ill and is wrong in 5% of the healthy. The test is positive. What is the chance that the person is ill?

Many people say 95%. In fact it is about 2%. Among a thousand people there is one ill person and about fifty healthy ones for whom the test was wrong. So after a positive result for a rare illness another test is usually done.

## Priors in perception

When we look at a shaded circle, we see a bump if it is lighter at the top and a dent if it is lighter at the bottom. The brain relies on light usually falling from above. This is also a prior, only nobody chose it consciously. According to the idea of the [Bayesian brain](/glossary/bayesian-brain/), there are many of them, and the worse the picture, the more they influence us.

## Where priors come from

- **From statistics**, for example how many people in a country have the illness.
- **From previous experience.** Yesterday’s conclusion becomes today’s prior.
- **From agreement.** If nothing is known, all the possibilities may be taken as equally likely. This is a choice too, and it is better to say so openly.

One value is dangerous. If the prior is exactly zero, no evidence will change it, because zero multiplied by anything is zero.
