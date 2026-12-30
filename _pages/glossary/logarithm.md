---
layout: term
permalink: /glossary/logarithm/
term: logarithm
title: "Logarithm"
aka: "Log, logarithmic scale, natural logarithm"
seo_title: "What a logarithm is and why language models need it"
seo_description: "A logarithm says how many times to multiply to get a number. It turns products into sums and saves language models from zeros. Explained with Python."
answer: "A logarithm answers the question of how many tens have to be multiplied together to get a given number. For 1,000 the answer is 3. The main thing about it is that it turns multiplication into addition and huge numbers into small ones. To judge a text, a language model has to multiply thousands of small probabilities, and without logarithms a computer would soon get plain zero. That is why the errors of such models are measured in logarithms."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Why the error of a language model is a logarithm"
sources:
  - "Kaplan, J., McCandlish, S., Henighan, T., et al. (2020). [Scaling laws for neural language models](https://arxiv.org/abs/2001.08361)."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [cross-entropy, logit, surprisal, perplexity]
og_image: https://modelsofmind.com/assets/img/glossary/card-logarithm.png
og_image_alt: "What a logarithm is and why language models need it"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/logarithm.liquid %}

## The number of zeros

100 is 10 · 10, so its logarithm is 2. For 1,000 it is 3, and for a million it is 6. For such round numbers the logarithm simply counts the zeros. Numbers in between get a fraction, for example the logarithm of 40 is about 1.6. Numbers below 1 have a negative logarithm. That of 0.1 is −1, because 0.1 is 1 divided by 10 once.

In place of 10 one can take another number, the base. In computer science it is often 2, and then the answer is measured in bits. In machine learning the base is usually the number $$e$$, about 2.718, because the formulas for [derivatives](/glossary/derivative/) are simplest with it. This is called the natural logarithm.

## Multiplication becomes addition

If you put 3 zeros after a 1 and then 2 more, you get 5 zeros. So the logarithm of a product is the sum of the logarithms.

$$\log(a \cdot b) = \log a + \log b$$

John Napier published this idea in 1614, and for more than three hundred years people used it to calculate. They looked up two logarithms in a table, added them and found the product in the same table backwards. Astronomers and sailors saved months of work.

```python
import math

for number in (1, 10, 1000, 1000000):
    print(f"{number:>8}   logarithm {math.log10(number):.0f}")
print("log 8 + log 5 =", round(math.log10(8) + math.log10(5), 4), "  log 40 =", round(math.log10(40), 4))

chances = [0.1] * 400          # a text of 400 words, each with a chance of 10%
product = 1
for chance in chances:
    product *= chance
print("product of the chances", product)
print("sum of the logarithms ", round(sum(math.log(chance) for chance in chances), 1))
```

<pre class="gl-out" markdown="0"><code>       1   logarithm 0
      10   logarithm 1
    1000   logarithm 3
 1000000   logarithm 6
log 8 + log 5 = 1.6021   log 40 = 1.6021
product of the chances 0.0
sum of the logarithms  -921.0</code></pre>

The first four lines show the logarithms of round numbers. Then comes a check, 8 times 5 is 40, and the logarithms of 8 and 5 add up to the logarithm of 40.

## Why language models can’t do without it

The last two lines are the reason why this word appears in every article about language models. Suppose a model reads a text of 400 words and gives every word a chance of 10%. The probability of the whole text is 0.1 multiplied by itself 400 times. A computer can’t store such a small number. It prints 0, and the result is lost.

The sum of the logarithms, which are natural ones here, is −921, an ordinary number that is easy to work with. So a model never multiplies the probabilities. It adds up their logarithms. [Cross-entropy](/glossary/cross-entropy/), the usual error of language models, is the mean of such logarithms with the opposite sign.

There is another convenience. The logarithm punishes confident mistakes. If the right word got a chance of 90%, the error is 0.1. If it got 1%, the error is 4.6, and with 0.01% it is already 9.2.

## Logarithmic scales

A graph often has marks 1, 10, 100, 1,000 at equal distances. This is a logarithmic scale. One can put a model with a hundred million weights and one with a hundred billion on it, and both will be seen.

On such a graph the error of language models goes down almost in a straight line as the model, the data and the time of training grow. In 2020 Jared Kaplan and his colleagues at OpenAI described this, and since then it has been possible to predict roughly how good a larger model will be before it has been trained.
