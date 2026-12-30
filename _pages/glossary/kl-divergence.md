---
layout: term
permalink: /glossary/kl-divergence/
term: kl-divergence
title: "KL divergence"
aka: "Kullback–Leibler divergence, relative entropy"
seo_title: "KL divergence, the price of a wrong expectation"
seo_description: "KL divergence says how much one distribution differs from another, in extra questions. Two cafés in Python, why the direction matters, and its use in AI."
answer: "KL divergence shows how much one probability distribution differs from another. It can be understood as a price. You expected one thing, the world works in another way, and the divergence says how many extra yes-or-no questions this mistake costs on average. It is zero when the distributions are the same. It isn’t an ordinary distance, because from A to B it is one number and from B to A another."
lessons:
  - url: /blog/2026/free-energy-principle/
    why: "How the free energy principle uses this number"
sources:
  - "Kullback, S., & Leibler, R. A. (1951). [On information and sufficiency](https://doi.org/10.1214/aoms/1177729694). Annals of Mathematical Statistics, 22(1), 79–86."
  - "Ouyang, L., Wu, J., Jiang, X., et al. (2022). [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155). NeurIPS."
near: [cross-entropy, entropy, knowledge-distillation, rlhf]
og_image: https://modelsofmind.com/assets/img/glossary/card-kl-divergence.png
og_image_alt: "KL divergence, the price of a wrong expectation"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/kl-divergence.liquid %}

## Someone else’s rules

There are two cafés. In the northern one half of the customers take coffee, and water is rare. In the southern one it is the other way round. As on the page about [entropy](/glossary/entropy/), you have to find out an order with yes-or-no questions.

A waiter from the south has come to work in the north and keeps his habits. He first asks whether it is water, because at home it was the most frequent answer. In the north this question is almost always wasted.

```python
import math

def kl(p, q):
    return sum(a * math.log2(a / b) for a, b in zip(p, q) if a > 0)

# what people order in two cafes: coffee, tea, juice, water
north = [1/2, 1/4, 1/8, 1/8]
south = [1/8, 1/8, 1/4, 1/2]
print("north, asked by north's rules", kl(north, north))
print("north, asked by south's rules", kl(north, south), "extra questions")

sure = [0.98, 0.01, 0.005, 0.005]
even = [0.25, 0.25, 0.25, 0.25]
print("sure from even", round(kl(sure, even), 2))
print("even from sure", round(kl(even, sure), 2))
```

<pre class="gl-out" markdown="0"><code>north, asked by north's rules 0.0
north, asked by south's rules 0.875 extra questions
sure from even 1.83
even from sure 3.49</code></pre>

By northern rules an order takes 1.75 questions on average, as on the page about entropy. None of them is extra, so the first line shows zero. By southern rules it takes 0.875 more. This excess is the KL divergence.

## The formula

$$D_{\text{KL}}(P \parallel Q) = \sum_{i} p_i \log_2 \frac{p_i}{q_i}$$

$$P$$ is how things really are, $$Q$$ is what was expected, and $$p_i$$ and $$q_i$$ are the probabilities of the same outcome in each. For every outcome we look how many times larger the real probability is than the expected one, take the logarithm, and average by the real probabilities. An outcome that really happens often weighs more.

If something was thought impossible and it happened after all, $$q_i$$ is zero and the divergence is infinite. No finite number of questions leads to an answer that isn’t on the list.

It is closely related to [cross-entropy](/glossary/cross-entropy/). Cross-entropy is all the questions that were asked, entropy is the unavoidable part, and the KL divergence is the difference between them.

## Why the direction matters

The last two lines of the output compare a confident distribution, where one outcome has 98%, with an even one, where each of the four has 25%. In one direction it is 1.83, in the other 3.49. So the order has to be chosen, and it changes the result.

Suppose we fit a simple bell to data with two hills, as in the picture. If the divergence is counted from the data to the bell, it is a disaster to leave a hill uncovered, so the bell stretches over both. If it is counted from the bell to the data, it is a disaster to stand on an empty place, so the bell hides under one hill and forgets the other.

## Where it turns up

**Training of assistants.** In [RLHF](/glossary/rlhf/) a model is rewarded for good answers and at the same time penalised if its probabilities drift far from what they were before this training. Without the penalty it quickly finds strange texts that get high marks from a second model, the judge, although they are useless to people.

**[Distillation](/glossary/knowledge-distillation/).** A small model learns to give the same probabilities as a large one, and the KL divergence says how far it still is.

**[Variational autoencoders](/glossary/latent-diffusion/).** These networks squeeze a picture into a short code. The divergence keeps these codes close to a simple bell curve. Then a random code can be taken from the bell and turned into a new picture.

**Theories of the brain.** In the [free energy principle](/glossary/free-energy-principle/) it measures how far the beliefs of the brain are from the best possible ones.

Solomon Kullback and Richard Leibler described it in 1951.
