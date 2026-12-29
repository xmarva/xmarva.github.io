---
layout: term
permalink: /glossary/overfitting/
term: overfitting
title: Overfitting
aka: Overtraining, high variance
seo_title: "Overfitting, how to spot it and what to do about it"
seo_description: "What overfitting is, why a perfect score on your own data should worry you, and what helps. Bend a curve yourself and watch the error, with Python code."
answer: Overfitting is when a model learns the examples by heart, typos included, and misses the rule behind them. On familiar data it is flawless, on new data it talks nonsense.
play:
  points: points the curve learns from
  fresh: new points it hasn’t seen
  degree: Degree of the polynomial
  seen: Error on its own points
  unseen: Error on new ones
  says:
    - "Too simple. Such a curve can hardly bend, so it misses both kinds of points."
    - "Just right. The curve has caught the wave and pays no attention to the noise."
    - "Better and better on its own points, already worse on new ones. This was the place to stop."
    - "The curve remembers every point and does whatever it likes in between."
  note: Fourteen points were taken from a sine wave and shaken a little with noise. The error on new ones is computed on two hundred other points, every fifth of which is shown. The curves are fitted by numpy, and the picture is cut off at the top and the bottom.
draw:
  label: "The error on its own pictures falls to zero, while on new ones it falls until pass 41 and then climbs."
  passes: "passes over the data"
  stop: "time to stop"
  fresh: "on new ones"
  own: "on its own"
  note: "A small network learns to read digits from three hundred pictures, and one label in ten is wrong on purpose. By pass 41 it reads 92% of new digits. After that it learns the wrong labels by heart and slides down to 86%."
lessons:
  - url: /blog/2026/ai-crypto-trading/
    why: "How a trading bot learned the past by heart, and what came of it"
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Dropout and label smoothing, two methods that keep a translation model from memorising examples"
sources:
  - "Dyson, F. (2004). [A meeting with Enrico Fermi](https://doi.org/10.1038/427297a). *Nature*, 427, 297."
  - "Mayer, J., Khairy, K., & Howard, J. (2010). [Drawing an elephant with four complex parameters](https://doi.org/10.1119/1.3254017). *American Journal of Physics*, 78(6), 648–649."
  - "Zhang, C., Bengio, S., Hardt, M., Recht, B., & Vinyals, O. (2017). [Understanding deep learning requires rethinking generalization](https://arxiv.org/abs/1611.03530). ICLR."
  - "Nakkiran, P., Kaplun, G., Bansal, Y., Yang, T., Barak, B., & Sutskever, I. (2020). [Deep double descent: where bigger models and more data hurt](https://arxiv.org/abs/1912.02292). ICLR."
near: [dropout, data-leakage, label-smoothing, gradient-descent, lora]
og_image: https://modelsofmind.com/assets/img/glossary/card-overfitting.png
og_image_alt: "Overfitting, how to spot it and what to do about it"
last_modified_at: 2026-12-29
---

{% include glossary/overfitting.liquid %}

## Four parameters and an elephant

In 1953 a young physicist, Freeman Dyson, brought his calculations to Enrico Fermi. They agreed with the experiment beautifully. Fermi asked how many parameters had been adjusted. Four, said Dyson. Fermi recalled that John von Neumann used to say that with four parameters he could fit an elephant, and with five he could make him wiggle his trunk.

That was the end of the conversation. Dyson saw that with four fitted parameters a good match proves nothing, and his group turned to other work. In 2010 three researchers from Dresden did draw the elephant. Four complex numbers were enough, and the fifth wiggled the trunk.

The moral is simple. Given enough freedom a model will agree with anything, and by itself that proves nothing.

## In numbers

Let us take fourteen points of a sine wave, shift them a little with noise and fit curves of different degrees to them. In the output seen is the error on these points and new the error on two hundred new ones.

```python
import numpy as np

rng = np.random.default_rng(12)
def measure(n):                         # a sine wave seen through noise
    x = np.sort(rng.uniform(0.02, 0.98, n))
    return x, np.sin(2 * np.pi * x) + rng.normal(0, 0.25, n)

x, y = measure(14)                      # what the model learns from
x_new, y_new = measure(200)             # what it will meet later
miss = lambda curve, x, y: np.sqrt(np.mean((curve(x) - y) ** 2))
for degree in (1, 3, 8, 10, 13):
    curve = np.polynomial.Polynomial.fit(x, y, degree, domain=[0, 1])
    seen, new = miss(curve, x, y), miss(curve, x_new, y_new)
    print(f"degree {degree:2}: seen {seen:.2f}, new {new:,.2f}")
```

<pre class="gl-out" markdown="0"><code>degree 1: seen 0.48, new 0.52
degree 3: seen 0.12, new 0.29
degree 8: seen 0.08, new 0.39
degree 10: seen 0.07, new 2.53
degree 13: seen 0.00, new 10,719.83</code></pre>

The curve of degree thirteen goes exactly through all fourteen points. Zero error, ready for the boss. On new data it is off by ten thousand, though the wave itself never goes beyond one.

The best one turned out to be degree three, which is far from perfect on its own points. It lost a little on what it knew and guessed the rule.

## How to notice

Hide a part of the data from the model and test it there from time to time.

{% include glossary/overfitting-stop.liquid %}

| Own data | New data | Diagnosis |
|---|---|---|
| bad | bad | underfitted, too simple or too little training |
| good | good | all is well |
| excellent | bad | overfitted |
| excellent | suspiciously excellent | check whether the answers got into the training data |

The last row of the table is [data leakage](/blog/2026/transformers-from-scratch-01-tokenization/#a-validation-split-that-doesnt-leak), and it happens more often than anyone likes to admit.

## What helps

- **More data.** Learning a million examples by heart is harder than understanding the rule.
- **Stopping in time.** Once the error on the hidden data starts to rise, enough is enough.
- **Getting in the way of cramming.** Dropout switches off random neurons at every step, and a penalty for large weights keeps the model from bending to every single example.
- **Spoiling the examples.** Turn a picture, cut out a piece, mix in some noise. No two examples are the same any more, and there is nothing to memorize.
- **A more modest model,** or training only a small addition to it, as [LoRA](/glossary/lora/) does.

## The strange thing about large networks

By all the rules, huge neural networks should overfit hopelessly. In 2016 Chiyuan Zhang and colleagues shuffled the labels of the pictures, and the network obediently learned complete nonsense by heart. So it can cram. Yet given honest data, the same network finds the pattern.

What’s more, if you keep making a model larger past the point where it has memorized everything, the error on new data sometimes starts to fall again. This is called double descent, and people still argue about why it happens.
