---
layout: term
permalink: /glossary/mutual-information/
term: mutual-information
title: "Mutual information"
aka: "MI"
seo_title: "Mutual information, how much one thing tells of another"
seo_description: "Mutual information says how many questions about one thing are saved by knowing another. Cards and dice in Python, and links that correlation can’t see."
answer: "Mutual information says how much we learn about one thing when we find out another. It is counted in bits, that is, in yes-or-no questions that no longer have to be asked. If two things aren’t connected at all, it is zero. Unlike correlation, it notices a connection of any shape. It is used to choose useful features in data, to study neurons and to train networks without labels."
lessons:
  - url: /blog/2026/transformer-architectures-12-clip/
    why: "How a picture and its caption learn to know each other"
sources:
  - "Cover, T. M., & Thomas, J. A. (2006). [Elements of information theory](https://doi.org/10.1002/047174882X) (2nd ed.). Wiley."
  - "van den Oord, A., Li, Y., & Vinyals, O. (2018). [Representation learning with contrastive predictive coding](https://arxiv.org/abs/1807.03748)."
near: [entropy, correlation, contrastive-learning, encoding-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-mutual-information.png
og_image_alt: "Mutual information, how much one thing tells of another"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/mutual-information.liquid %}

## A card and its suit

Someone has drawn a card from a deck of 52. To guess it with yes-or-no questions you need 5.7 of them on average. Now you are told that it is a heart. There are 13 cards left, and that takes 3.7 questions. The hint has saved 2 questions, so the card and its suit share 2 bits of information.

```python
import math
from collections import Counter

def information(pairs):
    n = len(pairs)
    both, left, right = Counter(pairs), Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    return sum(c / n * math.log2(c * n / (left[a] * right[b])) for (a, b), c in both.items())

deck = [(suit + str(rank), suit) for suit in "SHDC" for rank in range(13)]
print("card and its suit    ", information(deck), "bits out of", round(math.log2(52), 2))

square = [(x, x * x) for x in range(-4, 5)]
print("number and its square", round(information(square), 2), "bits")

dice = [(a, b) for a in range(6) for b in range(6)]
print("two dice             ", round(information(dice), 2), "bits")
```

<pre class="gl-out" markdown="0"><code>card and its suit     2.0 bits out of 5.7
number and its square 2.28 bits
two dice              0.0 bits</code></pre>

The first line shows exactly this. The third one takes two dice. If you know how the first one fell, you know nothing new about the second, and the mutual information is zero.

## A connection that correlation misses

The second line takes the numbers from −4 to 4 and their squares. As the page about [correlation](/glossary/correlation/) shows, the correlation here is zero, although the square is computed exactly from the number. Mutual information isn’t deceived and gives 2.28 bits. It doesn’t look for a straight line. It asks only whether one thing helps to guess the other.

## The formula

$$I(X; Y) = H(X) - H(X \mid Y)$$

Here $$X$$ is one thing, for example the card, and $$Y$$ is the other, for example its suit. $$H(X)$$ is the [entropy](/glossary/entropy/), the number of questions about $$X$$ while nothing is known. $$H(X \mid Y)$$ is the number of questions left once $$Y$$ is known. The difference is what $$Y$$ has told us.

It works the same way in both directions. The suit tells us as much about the card as the card tells us about the suit. If you know the card, you know the suit too, and to guess a suit from nothing takes exactly 2 questions, which is again 2 bits.

## Where it is used

**Choosing features.** If you want to predict whether a client will leave, you compute how much each column of the table tells about it. Those that share almost nothing with the answer are dropped.

**Neurons.** A researcher shows pictures to an animal and records the signals of one nerve cell. The mutual information between the pictures and these signals says how much this cell reports about what the animal sees.

**Learning without labels**, that is, without answers prepared by people. In [contrastive learning](/glossary/contrastive-learning/) a network has to find the right caption for a photo among many wrong ones. To do that, it must keep in its vectors what the photo and the caption have in common. It can be proved that the fewer mistakes the network makes in this search, the more mutual information its vectors are certain to hold.

## Why it is hard to measure

For cards everything can be counted by hand. For photos or sounds one would have to know how probable every possible picture is, and nobody does. On small data the estimate also comes out too high, because chance coincidences look like a connection. So for real data one uses approximations and compares them with the result on shuffled pairs, where no connection is left.
