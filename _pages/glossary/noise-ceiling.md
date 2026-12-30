---
layout: term
permalink: /glossary/noise-ceiling/
term: noise-ceiling
title: "Noise ceiling"
aka: "Ceiling of explainable variance, reliability ceiling"
seo_title: "Noise ceiling, the best score the data allows"
seo_description: "The noise ceiling is the best result any model can reach on noisy data. How it is estimated by repeating a measurement, why it matters, with an example."
answer: "The noise ceiling is the best result that even a perfect model could reach on the data there is. Measurements always have random errors in them, which no model can predict. A brain scanner, for example, gives a slightly different picture each time, even if a person listens to the same story. The ceiling is found by repeating the measurement and seeing how well the repeats agree with each other. Without it one can’t tell whether a model’s result is weak or almost the best possible."
draw:
  label: "The best possible correlation with the recording. One listening 0.45, two 0.58, ten 0.84."
  rows:
    - { name: "1 listening", width: 45, text: "0.45", rest: true }
    - { name: "2 listenings", width: 58, text: "0.58", rest: true }
    - { name: "10 listenings", width: 84, text: "0.84" }
  note: "A made-up example in which the noise is twice as strong as the signal. The bars show how closely a perfect model could match the recording after one, two or ten listenings. 1 would be a full match. The more repeats are averaged, the less noise is left and the higher the ceiling."
lessons:
  - url: /blog/2026/cognitive-science-01-fmri-encoding/
    why: "The noise ceiling for each point of the brain in a real recording"
sources:
  - "Schoppe, O., Harper, N. S., Willmore, B. D. B., King, A. J., & Schnupp, J. W. H. (2016). [Measuring the performance of neural models](https://doi.org/10.3389/fncom.2016.00010). Frontiers in Computational Neuroscience, 10, 10."
near: [encoding-model, fmri, data-leakage, paired-bootstrap]
og_image: https://modelsofmind.com/assets/img/glossary/card-noise-ceiling.png
og_image_alt: "Noise ceiling, the best score the data allows"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## An example with a school mark

Suppose two teachers mark the same essays and agree with each other only roughly. We make a program that marks essays too and compare it with the first teacher. If even the second teacher doesn’t agree with the first completely, it would be strange to demand this of the program. How well the two teachers agree tells us roughly what can be expected.

## How the ceiling is calculated

Agreement is measured by correlation. It is a number that is 1 when two rows of numbers rise and fall together exactly, and 0 when they have nothing in common.

1. The same thing is measured many times. A person, for example, listens to one story ten times in a scanner.
2. The repeats are divided into two halves, and each is averaged.
3. The correlation $$r$$ between the two halves is calculated.
4. The ceiling is the square root of it.

$$\text{ceiling} = \sqrt{r}$$

Why is there a root? In each half there is noise, so two halves differ for two reasons, the noise of one and the noise of the other. A perfect model has no noise of its own, only the recording has. It agrees with a recording better than two recordings agree with each other. The exact calculation gives the square root.

If the final comparison uses the mean of all the repeats, while $$r$$ was calculated from halves, $$r$$ is first corrected by the Spearman–Brown formula. It shows how much more reliable a mean becomes when it includes twice as many repeats.

## Checking the formula

Let us make up a signal that is the same every time and add noise to it, twice as strong as the signal itself. Here we know the truth, so we can look at whether the formula is right.

```python
import numpy as np

rng = np.random.default_rng(0)
signal = rng.normal(size=100_000)                          # what the brain does every time in the same way
def record(repeats):                                       # the mean of several recordings with noise
    return signal + rng.normal(0, 2, (repeats, len(signal))).mean(0)
corr = lambda a, b: np.corrcoef(a, b)[0, 1]

for repeats in (1, 2, 10):
    halves = corr(record(repeats), record(repeats))        # two recordings of the same thing
    print(f"{repeats:2} repeats   two recordings agree {halves:.2f}   ceiling {halves ** 0.5:.2f}"
          f"   a perfect model gets {corr(signal, record(repeats)):.2f}")
```

<pre class="gl-out gl-told" markdown="0"><code> 1 repeats   two recordings agree 0.20   ceiling 0.45   a perfect model gets 0.45
 2 repeats   two recordings agree 0.33   ceiling 0.58   a perfect model gets 0.58
10 repeats   two recordings agree 0.71   ceiling 0.84   a perfect model gets 0.85</code></pre>

Each of the two recordings is the mean of the number of repeats given at the start of the line. In the last column is the correlation of a perfect model, that is, of the signal itself, with the noisy recording. With one repeat it is only 0.45, though the model has no mistakes. The ceiling calculated from the two recordings alone gave the same number. With the mean of ten repeats the ceiling rises to 0.84. The perfect model got 0.85 here, because a ceiling found from two recordings is only an estimate.

## Why the noise ceiling is useful

Suppose a model predicts the response of a small part of the brain with a correlation of 0.3. If the ceiling there is 0.35, the model has taken almost everything that could be taken. If the ceiling is 0.9, it still has a long way to go.

In our lesson on brain recordings the ceiling was calculated for 81 thousand small volumes of the brain, called voxels. If the voxels are lined up by their ceiling, the one in the middle has only 0.34. So the results of the models were averaged only over the voxels where it is above 0.5.

The ceiling is needed not only for the brain. If people who marked data for a neural network agree with each other in 90% of cases, a model that agrees with one of them in 89% of cases is already about as good as another person. It is hard to get much higher until the labels themselves become more accurate.

The ceiling describes the data, and it can be raised by measuring more carefully or more times.
