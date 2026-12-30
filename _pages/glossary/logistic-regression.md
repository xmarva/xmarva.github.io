---
layout: term
permalink: /glossary/logistic-regression/
term: logistic-regression
title: "Logistic regression"
aka: "Logit model, binary classification"
seo_title: "Logistic regression, from hours of study to a chance"
seo_description: "Logistic regression answers yes-or-no questions with a probability. Twelve students and an exam in Python, how the boundary appears, and its place in networks."
answer: "Logistic regression answers questions with two possible answers, for example whether an email is spam or a student will pass. It multiplies the inputs by weights and adds them up, as a straight line does, and then bends the result so that it lies between 0 and 1. This number is read as a probability. The model is small, clear and reliable, so it is still the first thing to try."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "A yes-or-no answer for every pair of a picture and a caption"
sources:
  - "Berkson, J. (1944). [Application of the logistic function to bio-assay](https://doi.org/10.2307/2280041). Journal of the American Statistical Association, 39(227), 357–365."
  - "Goodfellow, I., Bengio, Y., & Courville, A. (2016). [Deep learning](https://www.deeplearningbook.org/). MIT Press."
near: [sigmoid, logit, cross-entropy, softmax]
og_image: https://modelsofmind.com/assets/img/glossary/card-logistic-regression.png
og_image_alt: "Logistic regression, from hours of study to a chance"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/logistic-regression.liquid %}

## Will the student pass?

Twelve students prepared for an exam for different numbers of hours. Some passed and some failed. We would like to know the chance of a student who has prepared for five hours.

A straight line isn’t suitable. For someone who prepared for 20 hours it would give a chance of more than 100%, and for someone who didn’t prepare at all a negative one. So the line is used only to compute an intermediate score, which has nothing to do with the exam mark. Then this score is turned into a chance with the [sigmoid](/glossary/sigmoid/).

$$p = \frac{1}{1 + e^{-(w x + b)}}$$

Here $$x$$ is the number of hours, $$w$$ is the weight, $$b$$ is a constant, and $$p$$ is the chance of passing.

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

# hours of preparation and whether the exam was passed
hours = np.array([0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7]).reshape(-1, 1)
passed = np.array([0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1])

model = LogisticRegression(C=1000).fit(hours, passed)
weight, start = model.coef_[0, 0], model.intercept_[0]
print(f"score = {weight:.2f} * hours - {-start:.2f}")
print(f"half and half at {-start / weight:.1f} hours")
for h in (1, 3, 5):
    print(f"hours {h}   score {weight * h + start:5.2f}   chance {model.predict_proba([[h]])[0, 1]:.0%}")
```

<pre class="gl-out" markdown="0"><code>score = 1.38 * hours - 4.51
half and half at 3.3 hours
hours 1   score -3.13   chance 4%
hours 3   score -0.37   chance 41%
hours 5   score  2.39   chance 92%</code></pre>

After one hour the chance is 4%, after three it is 41%, after five 92%. The score is zero at 3.3 hours, and there the chance is exactly one half. This is the boundary. On one side of it the model answers “no”, on the other “yes”.

## What the weight means

The weight 1.38 says how much the score grows with each hour. The score itself is the [logit](/glossary/logit/), the logarithm of the odds. With each hour the odds of passing are multiplied by $$e^{1.38}$$, which is almost four. Doctors read their models in the same way, for example “smoking raises the odds of this illness by such and such a factor”.

## How it learns

For every student the model names a chance, and the loss looks at the chance of what really happened. If the model promised 92% and the student passed, the penalty is small. If the student failed, it is large. This is [cross-entropy](/glossary/cross-entropy/). Its shape is [convex](/glossary/convexity/), so training always comes to the same answer.

One detail is important. If every student who passed had prepared longer than every student who failed, the weight would grow without end, because an ever steeper curve would be slightly better every time. For this reason a small penalty for large weights, [regularization](/glossary/regularization/), is almost always added.

## Its place in large networks

The last layer of a network that answers yes or no is logistic regression. The only difference is that in place of hours it receives features the network has found itself. When there are many possible answers, the sigmoid is replaced by [softmax](/glossary/softmax/). A language model does this at every step, and its answers are all the words and pieces of words it knows.
