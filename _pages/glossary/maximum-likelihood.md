---
layout: term
permalink: /glossary/maximum-likelihood/
term: maximum-likelihood
title: "Maximum likelihood"
aka: "Maximum likelihood estimation, MLE"
seo_title: "Maximum likelihood, the principle behind model training"
seo_description: "Maximum likelihood picks the explanation under which the data look least surprising. Five eggs in Python, secret tank factories, and why language models use it."
answer: "Maximum likelihood is a way to choose among explanations. For each of them one asks how probable the data we have seen would be if it were true. The explanation that gives the data the highest probability wins. Language models are trained in this way. Their weights are changed until real texts become as probable as possible from the model’s point of view."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "The principle by which a language model is trained"
sources:
  - "Fisher, R. A. (1922). [On the mathematical foundations of theoretical statistics](https://doi.org/10.1098/rsta.1922.0009). Philosophical Transactions of the Royal Society A, 222, 309–368."
  - "Ruggles, R., & Brodie, H. (1947). [An empirical approach to economic intelligence in World War II](https://doi.org/10.1080/01621459.1947.10501915). Journal of the American Statistical Association, 42(237), 72–91."
near: [cross-entropy, bayes-theorem, logarithm, mean-squared-error]
og_image: https://modelsofmind.com/assets/img/glossary/card-maximum-likelihood.png
og_image_alt: "Maximum likelihood, the principle behind model training"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/maximum-likelihood.liquid %}

## Five eggs

You have weighed five eggs, and they are 52, 55, 57, 58 and 63 grams. The weights of eggs follow a [bell curve](/glossary/normal-distribution/) with a spread of about 4 grams. What is the mean weight of eggs from this farm?

Let us try several guesses. For each one we find how probable every egg is under the bell with this mean, and multiply the five numbers. This product is called the likelihood.

```python
import math

eggs = [52, 55, 57, 58, 63]                         # grams

def density(x, mean, spread=4):
    return math.exp(-((x - mean) / spread) ** 2 / 2) / (spread * math.sqrt(2 * math.pi))

for mean in (50, 55, 57, 59, 64):
    likelihood = math.prod(density(x, mean) for x in eggs)
    print(f"mean {mean}   likelihood {likelihood:.1e}   sum of logarithms {math.log(likelihood):6.1f}")
print("mean of the eggs", sum(eggs) / len(eggs))
```

<pre class="gl-out" markdown="0"><code>mean 50   likelihood 5.9e-10   sum of logarithms  -21.2
mean 55   likelihood 6.7e-07   sum of logarithms  -14.2
mean 57   likelihood 1.3e-06   sum of logarithms  -13.6
mean 59   likelihood 6.7e-07   sum of logarithms  -14.2
mean 64   likelihood 5.9e-10   sum of logarithms  -21.2
mean of the eggs 57.0</code></pre>

If the mean were 50 grams, an egg of 63 grams would be almost a miracle, and the whole product is tiny. At 57 the likelihood is the greatest, over two thousand times greater than at 50. And the ordinary mean of the five eggs is also 57. This isn’t a coincidence. For a bell curve, maximum likelihood always leads to the mean, and this is where the [mean squared error](/glossary/mean-squared-error/) comes from.

## Logarithms in place of products

The product of many probabilities quickly becomes too small for a computer. So their [logarithms](/glossary/logarithm/) are added up. The larger the product, the larger the sum, and the best guess remains the same. In the output it is the last column.

## How language models are trained

A model reads a real text and gives a probability to each next token, that is, a word or a piece of a word. The likelihood of the text is the product of these probabilities. Training makes it as large as possible.

The usual loss of a language model, [cross-entropy](/glossary/cross-entropy/), is the mean of the same logarithms with a minus sign. To make the cross-entropy smaller and the likelihood larger is the same thing. So the words “the model was trained on the internet” mean that its weights were chosen so that the internet surprises it as little as possible.

## Where the method misleads

It knows nothing except the data it was given. If a coin was tossed three times and fell heads three times, the most likely explanation is that it always falls heads.

It can also lean to one side. In the Second World War the Allies wanted to know how many tanks Germany was making, and they looked at the serial numbers on captured ones. If the largest number seen is 60, maximum likelihood says that there are 60 tanks. There can’t be fewer, and the more there are, the less probable it was to meet exactly these numbers. But it is unlikely that the tank with the highest number was among the captured ones, so the real figure is almost certainly higher. The statisticians added a correction and got 246 tanks a month. Ordinary intelligence spoke of 1,400. After the war the German records showed 245.

To avoid hasty conclusions, one adds what was known before. This is done by [Bayes’ theorem](/glossary/bayes-theorem/) with its [prior](/glossary/prior/), and in networks by [regularization](/glossary/regularization/).
