---
layout: term
permalink: /glossary/regularization/
term: regularization
title: "Regularization"
aka: "Regularisation, L1 and L2 penalty, ridge, lasso"
seo_title: "Regularization, or how to stop a model learning noise"
seo_description: "Regularization adds a price for complexity, so a model learns the rule and skips the noise. L1 and L2 compared in Python on 40 patients and 30 measurements."
answer: "Regularization is any measure that keeps a model from fitting the training data too closely. Most often a penalty is added to the error, and it grows with the size of the weights. Now the model has to pay for every weight and uses it only if it really helps. On the examples it has seen it becomes slightly worse, and on new ones much better."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "What keeps a small model from memorizing its training text"
sources:
  - "Tibshirani, R. (1996). [Regression shrinkage and selection via the lasso](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x). Journal of the Royal Statistical Society: Series B, 58(1), 267–288."
  - "Hoerl, A. E., & Kennard, R. W. (1970). [Ridge regression: biased estimation for nonorthogonal problems](https://doi.org/10.1080/00401706.1970.10488634). Technometrics, 12(1), 55–67."
near: [overfitting, dropout, adamw, label-smoothing]
og_image: https://modelsofmind.com/assets/img/glossary/card-regularization.png
og_image_alt: "Regularization, or how to stop a model learning noise"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/regularization.liquid %}

## A model that explains everything

Suppose doctors have 30 measurements for each of 40 patients, and they want to predict how an illness will go. Only two of the measurements have anything to do with it. The other 28 are noise, that is, numbers that have no connection with the illness. But among them there will always be some that by accident rise and fall together with the answer in these 40 people. The model takes them for a rule. This is [overfitting](/glossary/overfitting/).

```python
import numpy as np
from sklearn.linear_model import Lasso, LinearRegression, Ridge

rng = np.random.default_rng(0)
x = rng.normal(size=(40, 30))                       # 40 patients, 30 measurements
y = 4 * x[:, 0] - 3 * x[:, 1] + rng.normal(size=40)  # only two of them matter
new_x = rng.normal(size=(1000, 30))
new_y = 4 * new_x[:, 0] - 3 * new_x[:, 1] + rng.normal(size=1000)

for name, model in (("none", LinearRegression()), ("L2", Ridge(5)), ("L1", Lasso(0.2))):
    model.fit(x, y)
    seen = ((model.predict(x) - y) ** 2).mean()
    fresh = ((model.predict(new_x) - new_y) ** 2).mean()
    zeros = (model.coef_ == 0).sum()
    print(f"{name:5} error on seen {seen:.2f}   on new {fresh:.2f}   zero weights {zeros}")
```

<pre class="gl-out" markdown="0"><code>none  error on seen 0.07   on new 5.28   zero weights 0
L2    error on seen 0.62   on new 4.34   zero weights 0
L1    error on seen 0.83   on new 1.49   zero weights 23</code></pre>

Without any restriction the error on the patients it has seen is 0.07, almost perfect. On a thousand new ones it is 5.28. The program added random noise to every answer, and this noise can’t be predicted. Its mean square is 1, so an honest error can’t be lower than about 1. A result of 0.07 already tells us that the model has learned the noise by heart.

## Two kinds of penalty

**L2** adds the sum of the squares of all the weights to the error. It is expensive to have one very large weight, so all of them shrink a little. It is also called ridge regression. In the example the error on new patients falls to 4.34.

**L1** adds the sum of the weights without their signs. Here even a tiny weight costs something, so the model gives up everything it can do without. Of the 30 weights 23 became exact zeros, and the error is 1.49, which is close to the limit. This method is known as the lasso, and Robert Tibshirani published it in 1996.

$$\text{loss} = \text{error} + \lambda \sum_i \lvert w_i \rvert$$

Here $$w_i$$ are the weights, and the number $$\lambda$$ (lambda) sets the price. If it is zero, there is no penalty. If it is too large, the model is afraid to use even what is useful. A good value is found on examples that didn’t take part in training.

L1 won here because only two measurements out of 30 mattered. When everything matters a little, L2 is usually better.

## What it looks like in neural networks

In networks a very similar method, [weight decay](/glossary/adamw/), is usually used in place of an L2 penalty. At each step all the weights are made smaller by a tiny fraction, and only those that training keeps supporting remain large.

There are other ways to the same goal. [Dropout](/glossary/dropout/) switches off random cells during training. [Label smoothing](/glossary/label-smoothing/) doesn’t let the model be completely sure. One can also stop training as soon as the error on held-out examples begins to grow, or show each picture turned and cropped in different ways.

The most reliable remedy is more data. A coincidence that holds for 40 patients falls apart with 40,000.
