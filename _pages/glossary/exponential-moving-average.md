---
layout: term
permalink: /glossary/exponential-moving-average/
term: exponential-moving-average
title: "Exponential moving average"
aka: "EMA, exponential smoothing"
seo_title: "Exponential moving average, a mean that slowly forgets"
seo_description: "An exponential moving average smooths a jumping series and needs only one stored number. See in Python how it calms a training curve, and where Adam uses it."
answer: "An exponential moving average is a mean in which new values count more and old ones are gradually forgotten. To update it, take most of the old mean and add a small part of the new value. There is no need to keep the history, one number is enough. This is how jumping training curves are smoothed. The same mean works inside Adam and helps image generators to give cleaner pictures."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "How a moving average works inside an optimizer"
sources:
  - "Kingma, D. P., & Ba, J. (2014). [Adam: a method for stochastic optimization](https://arxiv.org/abs/1412.6980). ICLR 2015."
  - "Ho, J., Jain, A., & Abbeel, P. (2020). [Denoising diffusion probabilistic models](https://arxiv.org/abs/2006.11239). NeurIPS."
near: [adam, momentum, rmsnorm, diffusion-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-exponential-moving-average.png
og_image_alt: "Exponential moving average, a mean that slowly forgets"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/exponential-moving-average.liquid %}

## An average that forgets

You want to know how long the road to work takes. The mean over ten years is of little use, because you have moved house since then. Yesterday’s trip alone won’t do either, because there might have been an accident. You need a mean that remembers recent days well and the distant past hardly at all.

An exponential moving average does this in one line.

$$m \leftarrow \beta\, m + (1 - \beta)\, x$$

The arrow means that the old mean is replaced by a new one. Here $$m$$ is the mean, $$x$$ is the new value, and $$\beta$$ is the part of the old mean that is kept. With $$\beta = 0.9$$ yesterday’s value has a weight of 0.1, the one before it 0.09, then 0.081 and so on. Each weight is a tenth smaller than the one before.

Roughly speaking, such a mean looks back over $$1 / (1 - \beta)$$ values. For 0.9 this is ten values, for 0.98 fifty.

## Smoothing the curve of training

The error of a model jumps from step to step, because each step uses a new portion of examples, called a [batch](/glossary/stochastic-gradient-descent/). Take such a jumping series that falls from 4 to 2 over 200 steps.

```python
import numpy as np

rng = np.random.default_rng(3)
noisy = np.linspace(4, 2, 200) + rng.normal(0, 0.5, 200)     # the error during training

for keep in (0.0, 0.9, 0.98):
    average, line = 0.0, []
    for step, value in enumerate(noisy, start=1):
        average = keep * average + (1 - keep) * value
        line.append(average / (1 - keep ** step))            # the correction for the start
    line = np.array(line)
    jump = np.abs(np.diff(line[20:])).mean()
    print(f"keep {keep:<4}   mean jump {jump:.3f}   at the end {line[-1]:.2f}   first {line[0]:.2f}")
```

<pre class="gl-out" markdown="0"><code>keep 0.0    mean jump 0.573   at the end 2.31   first 5.02
keep 0.9    mean jump 0.043   at the end 2.17   first 5.02
keep 0.98   mean jump 0.012   at the end 2.53   first 5.02</code></pre>

Without smoothing, neighbouring values differ by 0.57 on average. With $$\beta = 0.9$$ this falls to 0.043, and with 0.98 to 0.012. But smoothness has its price. The third line ends at 2.53, although the series has already come down to about 2. The more a mean remembers, the later it notices a change.

## The trouble at the start

At first the mean is zero, and it needs time to come up to the real values. After the first step with $$\beta = 0.98$$ it holds only 2% of the value. So the program divides the mean by $$1 - \beta^t$$, where $$t$$ is the number of the step. At the first step it divides by 0.02 and gets the first value exactly. In the output it is the column with 5.02. After a few hundred steps this correction no longer changes anything.

## Where it is used

[Adam](/glossary/adam/), one of the most widely used ways to train networks, keeps two such means for every weight, one of the gradients and one of their squares. The correction for the start comes from there too.

In image generators the weights themselves are averaged. During training a second copy of the model is kept, and it follows the first one slowly, often with $$\beta = 0.9999$$. The first copy trembles from batch to batch, and the second is calm, so pictures are made with the second.
