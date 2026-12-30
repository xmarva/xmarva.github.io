---
layout: term
permalink: /glossary/confidence-interval/
term: confidence-interval
title: "Confidence interval"
aka: "CI, margin of error"
seo_title: "Confidence interval, how exact a test score really is"
seo_description: "A confidence interval gives a range where the true value probably lies. A model’s 84% on 100, 1,000 and 10,000 questions in Python, and what 95% really means."
answer: "A confidence interval is a range of values that is given instead of a single number. It shows how far an estimate may be from the truth because we have seen only some of the cases. The phrase “84%, plus or minus 7” describes such an interval. The more cases, the narrower it is. A 95% interval is built by a method that covers the true value in 95 cases out of 100 when the test is repeated."
lessons:
  - url: /blog/2026/transformers-from-scratch-04-evaluation/
    why: "How to tell a real improvement from luck"
sources:
  - "Neyman, J. (1937). [Outline of a theory of statistical estimation based on the classical theory of probability](https://doi.org/10.1098/rsta.1937.0005). Philosophical Transactions of the Royal Society A, 236(767), 333–380."
  - "Brown, L. D., Cai, T. T., & DasGupta, A. (2001). [Interval estimation for a binomial proportion](https://doi.org/10.1214/ss/1009213286). Statistical Science, 16(2), 101–133."
near: [paired-bootstrap, central-limit-theorem, variance, data-leakage]
og_image: https://modelsofmind.com/assets/img/glossary/card-confidence-interval.png
og_image_alt: "Confidence interval, how exact a test score really is"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/confidence-interval.liquid %}

## The same 84%

Two teams say that their models answer 84% of questions correctly. One used 100 questions, the other 10,000. Do these numbers mean the same?

```python
import math, random

def interval(right, questions):
    share = right / questions
    half = 1.96 * math.sqrt(share * (1 - share) / questions)
    return share - half, share + half

for right, questions in ((84, 100), (840, 1000), (8400, 10000)):
    low, high = interval(right, questions)
    print(f"{right:4} of {questions:5}   from {low:.1%} to {high:.1%}")

random.seed(0)
caught = 0
for _ in range(10_000):                               # a model whose real score is 84%
    right = sum(random.random() < 0.84 for _ in range(200))
    low, high = interval(right, 200)
    caught += low < 0.84 < high
print("intervals that contain the real score", caught / 10_000)
```

<pre class="gl-out" markdown="0"><code>  84 of   100   from 76.8% to 91.2%
 840 of  1000   from 81.7% to 86.3%
8400 of 10000   from 83.3% to 84.7%
intervals that contain the real score 0.9383</code></pre>

In the first case the real level of the model may be anywhere from 77% to 91%. In the second it is almost exactly 84%. So a rival with 87% on a hundred questions may well be no better than yours.

## Where the formula comes from

The share of right answers is a mean of zeros and ones. By the [central limit theorem](/glossary/central-limit-theorem/) such means are distributed along a bell curve, and in a bell curve 95% of the values lie within 1.96 deviations of the middle. This is where the number 1.96 comes from.

$$p \pm 1.96 \sqrt{\frac{p(1-p)}{n}}$$

Here $$p$$ is the share of right answers and $$n$$ is the number of questions. Since $$n$$ stands under a root, an interval half as wide needs four times as many questions.

## What the 95% means

It is tempting to say that the true value lies in this interval with a probability of 95%. Strictly speaking, the promise is about the method. If one test after another is carried out and an interval is built each time, about 95 of every 100 will cover the truth. About a particular one we don’t know whether it is lucky or not.

The last line of the output checks the promise. The program invented a model whose real level is 84%, tested it 10,000 times on 200 questions and counted how often the interval was right. It came out at 93.8%, a little less than promised, because our formula is approximate. With few questions or with shares close to 0% or 100% it is worth using a more exact one, for example Wilson’s formula.

## When models are compared

Both models are usually given the same questions. Then it is better to look at the difference on each question than to compare two separate intervals. If both fail on the same hard questions, their difference is known far more exactly than either score. The [paired bootstrap](/glossary/paired-bootstrap/) does this. Many times it draws a random set from the same questions and watches how the difference changes, so it needs no formula.

And the interval speaks only of the luck in choosing the questions. If the questions leaked into the training data or resemble real life poorly, it will be narrow and still useless. This is described on the page about [data leakage](/glossary/data-leakage/).
