---
layout: term
permalink: /glossary/entropy/
term: entropy
title: "Entropy"
aka: "Information entropy, Shannon entropy"
seo_title: "Entropy in information theory, counted in questions"
seo_description: "Entropy says how uncertain an answer is, in yes-or-no questions. Coffee orders and a biased coin in Python, Shannon’s formula and entropy in language models."
answer: "Entropy measures how uncertain something is before we learn the answer. It is counted in bits, and one bit is one question that can be answered yes or no. If an outcome is known in advance, the entropy is zero. If all the outcomes are equally probable, it is the greatest. Entropy says how far a text or a file can be compressed, and by it one can see whether a language model is confident about the next word."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "How a model’s doubt about the next word is measured"
sources:
  - "Shannon, C. E. (1948). [A mathematical theory of communication](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x). Bell System Technical Journal, 27(3), 379–423."
  - "MacKay, D. J. C. (2003). [Information theory, inference, and learning algorithms](https://www.inference.org.uk/mackay/itila/). Cambridge University Press."
near: [surprisal, cross-entropy, kl-divergence, probability-distribution]
og_image: https://modelsofmind.com/assets/img/glossary/card-entropy.png
og_image_alt: "Entropy in information theory, counted in questions"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/entropy.liquid %}

## How many questions are needed

A customer in a café has ordered one of four drinks. You didn’t hear which one, and you may ask only questions with a yes or no answer. If all the drinks are ordered equally often, two questions are needed. The first splits the four drinks into two pairs, the second chooses within a pair.

But suppose that half of the customers take coffee, a quarter take tea, and juice and water get one eighth each. Then it is better to ask at once whether it is coffee. In half of the cases one question is enough. Tea takes two, juice and water take three. On average this makes

$$\tfrac{1}{2} \cdot 1 + \tfrac{1}{4} \cdot 2 + \tfrac{1}{8} \cdot 3 + \tfrac{1}{8} \cdot 3 = 1.75.$$

This average is the entropy. The frequent answers are found quickly, so there are fewer questions than two.

## The formula

An outcome with probability $$p$$ takes $$-\log_2 p$$ questions. This number says how many times in a row 1 has to be halved to get $$p$$. For 1/2 it is 1, for 1/4 it is 2, for 1/8 it is 3. This number is called [surprisal](/glossary/surprisal/). Entropy, $$H$$, is the average surprisal, and $$p_i$$ is the probability of each outcome.

$$H = -\sum_{i} p_i \log_2 p_i$$

```python
import math

def entropy(chances):
    return -sum(p * math.log2(p) for p in chances if p > 0)

print("four equal answers      ", entropy([1/4, 1/4, 1/4, 1/4]))
print("one answer is frequent  ", entropy([1/2, 1/4, 1/8, 1/8]))
print("the answer is known     ", abs(entropy([1.0])))
print("a fair coin             ", entropy([0.5, 0.5]))
print("a coin that likes heads ", round(entropy([0.9, 0.1]), 2))

text = "the more letters repeat the easier it is to guess the next one"
shares = [text.count(c) / len(text) for c in set(text)]
print("a letter of this line   ", round(entropy(shares), 2))
```

<pre class="gl-out" markdown="0"><code>four equal answers       2.0
one answer is frequent   1.75
the answer is known      0.0
a fair coin              1.0
a coin that likes heads  0.47
a letter of this line    3.41</code></pre>

A fair coin gives exactly one bit. A coin that falls heads nine times out of ten gives only 0.47, because we almost always know the answer already.

In the last line are the letters of an ordinary sentence. If all 26 letters and the space were equally frequent, a letter would take 4.75 bits. In this sentence it takes 3.41, since *e* and *t* occur much more often than *m*. This is the reason why texts can be compressed. A compression program gives short codes to frequent things and long codes to rare ones, and if it codes the letters one by one, it can’t go below the entropy.

## Where the word comes from

Claude Shannon introduced this quantity in 1948, when he was working on telephone communication. The word itself he took from physics, where entropy describes how many ways the particles of a gas can be arranged. The formulas look the same, but here we speak about knowledge, and heat isn’t involved.

## Entropy in language models

A model gives every possible next word a probability. After “The capital of France is” almost all the probability goes to one word, and the entropy is close to zero. After “My favourite food is” there are many good continuations, and the entropy is high. From this one can see where the model hesitates. High entropy often comes together with [hallucinations](/glossary/hallucination/), though a model may also be mistaken with full confidence.

Temperature, the setting for randomness in chatbots, controls the same thing by hand. The higher it is, the more even the probabilities and the greater the entropy.

And if the questions were planned for one set of probabilities while the real ones are different, the average number of questions is called [cross-entropy](/glossary/cross-entropy/). It is what a language model reduces while it learns.
