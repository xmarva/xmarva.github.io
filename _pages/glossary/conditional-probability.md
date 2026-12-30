---
layout: term
permalink: /glossary/conditional-probability/
term: conditional-probability
title: "Conditional probability"
aka: "Probability given a condition"
seo_title: "Conditional probability, or how one fact changes odds"
seo_description: "Conditional probability is the chance of an event once something else is known. Passengers of the Titanic in Python, a common mix-up, and language models."
answer: "Conditional probability is the chance of an event when something else is already known. Among all the passengers of the Titanic in a well-known data set 38% survived, and among the women 74%. The question is the same, but the fact “this is a woman” changes the answer. Language models are built on this idea. They give the chance of the next word when all the previous ones are known."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "How a model finds the chance of a word given the text before it"
sources:
  - "Kaggle. [Titanic: machine learning from disaster](https://www.kaggle.com/c/titanic). The training data, 891 passengers."
  - "Deisenroth, M. P., Faisal, A. A., & Ong, C. S. (2020). [Mathematics for machine learning](https://mml-book.github.io/). Cambridge University Press."
near: [bayes-theorem, probability-distribution, perplexity, prior]
og_image: https://modelsofmind.com/assets/img/glossary/card-conditional-probability.png
og_image_alt: "Conditional probability, or how one fact changes odds"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/conditional-probability.liquid %}

## The same question about a smaller group

To find a conditional probability, throw away everybody who doesn’t fit the condition and count again among those who are left.

```python
# passengers of the Titanic from the well-known data set of 891 people
saved = {"women": 233, "men": 109}
lost = {"women": 81, "men": 468}

everyone = sum(saved.values()) + sum(lost.values())
print(f"saved                {sum(saved.values()) / everyone:.0%}")
print(f"saved, given a woman {saved['women'] / (saved['women'] + lost['women']):.0%}")
print(f"saved, given a man   {saved['men'] / (saved['men'] + lost['men']):.0%}")
print(f"a woman, given saved {saved['women'] / sum(saved.values()):.0%}")
```

<pre class="gl-out" markdown="0"><code>saved                38%
saved, given a woman 74%
saved, given a man   19%
a woman, given saved 68%</code></pre>

There are 891 passengers in the data, and 342 of them survived, that is 38%. If we know that the passenger was a woman, 314 people are left, and 233 of them survived. The answer is 74%. For men it is 19%.

It is written with a vertical line, which is read as “given that”.

$$P(\text{survived} \mid \text{woman}) = \frac{P(\text{survived and woman})}{P(\text{woman})}$$

## A common mix-up

Look at the last line of the output. The chance that a woman survived is 74%, and the chance that a survivor was a woman is 68%. These are answers to different questions, though the words are almost the same.

Here the numbers are close, but they can also be far apart. Almost every professional basketball player is tall, and yet almost no tall person plays basketball professionally. In court, in medicine and in the news people confuse these two directions all the time. To go from one to the other correctly, [Bayes’ theorem](/glossary/bayes-theorem/) is used.

## Independent events

Sometimes a condition changes nothing. If a coin has just fallen heads, the chance of heads on the next throw is still one half. Then the events are called independent.

## The whole of a language model in one formula

A language model reads a text token by token, that is, by words and pieces of words, and computes one conditional probability after another.

$$P(\text{next token} \mid \text{all the tokens before it})$$

After “She opened the” it gives a high chance to “door” and “window”. After “She opened the bottle and poured the” the chances are quite different, because more is known.

The probability of a whole text is found by multiplying them. Take the chance of the first word, multiply it by the chance of the second given the first, then by the chance of the third given the first two and so on. The number [perplexity](/glossary/perplexity/), by which language models are compared, comes from this product.

In image generators the condition is your description. The model draws a picture that is likely given this text, and [classifier-free guidance](/glossary/classifier-free-guidance/) makes the condition count more strongly.
