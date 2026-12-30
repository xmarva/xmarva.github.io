---
layout: term
permalink: /glossary/cosine-similarity/
term: cosine-similarity
title: "Cosine similarity"
aka: "Cosine distance, cosine"
seo_title: "Cosine similarity, how alike two texts are in numbers"
seo_description: "Cosine similarity compares two vectors by the angle between them. The formula worked out by hand, why length is ignored, and what a value like 0.8 tells you."
answer: "Cosine similarity is a number that shows how alike two vectors are, that is, two lists of numbers. Texts are turned into such lists so that they can be searched and compared. Each list can be pictured as an arrow. If two arrows point in the same direction, the cosine is 1. If they have nothing in common, it is 0, and if they are opposite, it is −1. How long the arrows are doesn’t matter, so a short note and a long article about the same thing turn out to be alike."
draw:
  label: "Cosine between a short note about coffee with milk and two texts. 1.00 with a long article about coffee, 0 with a train schedule."
  rows:
    - { name: "article on coffee", width: 100, text: "1.00" }
    - { name: "train schedule", width: 0, text: "0.00", rest: true }
  note: "How alike a short note about coffee with milk is to a long article about coffee and to a train schedule. The texts were compared by how many times four words occur in them."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "How papers are found by the cosine, and why ready vectors often come out too much alike"
sources:
  - "Manning, C. D., Raghavan, P., & Schütze, H. (2008). [Introduction to information retrieval, chapter 6](https://nlp.stanford.edu/IR-book/). Cambridge University Press."
near: [embedding, bi-encoder, vector-database, contrastive-learning]
og_image: https://modelsofmind.com/assets/img/glossary/card-cosine-similarity.png
og_image_alt: "Cosine similarity, how alike two texts are in numbers"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## The formula

$$\cos(a, b) = \frac{a \cdot b}{\lVert a \rVert \, \lVert b \rVert} = \frac{a_1 b_1 + a_2 b_2 + \dots + a_n b_n}{\sqrt{a_1^2 + \dots + a_n^2}\,\sqrt{b_1^2 + \dots + b_n^2}}$$

Here $$a$$ and $$b$$ are two lists of $$n$$ numbers. Above the line the numbers in the same places are multiplied and added up. Below it are the lengths of the two vectors. They are found by the Pythagorean theorem, as the length of an arrow on squared paper.

Take $$a = (3, 4)$$ and $$b = (4, 3)$$. Above the line there is $$3 \cdot 4 + 4 \cdot 3 = 24$$. Each vector has a length of 5, so below it there is 25. The cosine is $$24 / 25 = 0.96$$, the arrows point almost the same way.

## Why the length is ignored

We describe three texts by how many times four words occur in them, coffee, milk, train and ticket. In a short note coffee and milk occur once each, in a long article 20 and 18 times, and train occurs there once. In a train schedule there are only the other two.

```python
import numpy as np

def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

words = ["coffee", "milk", "train", "ticket"]            # how many times each word occurs in a text
note     = np.array([1, 1, 0, 0])
article  = np.array([20, 18, 1, 0])
schedule = np.array([0, 0, 2, 1])

for name, text in (("long article about coffee", article), ("train schedule", schedule)):
    print(f"{name:26} cosine {cosine(note, text):.2f}   distance {np.linalg.norm(note - text):.1f}")
```

<pre class="gl-out" markdown="0"><code>long article about coffee  cosine 1.00   distance 25.5
train schedule             cosine 0.00   distance 2.6</code></pre>

The cosine shows that the note and the article are about the same thing, the cosine is 0.998, or 1.00 after rounding, and that the note has nothing in common with the schedule, 0.00. The ordinary distance between the lists (*distance*) says the opposite. The smaller it is, the closer the texts, and it is 2.6 to the schedule and 25.5 to the article. This is only because the note and the schedule are both short.

## What a value means

One would like to have a rule such as “above 0.8 means alike”. There is no such rule. Each network that turns texts into vectors has its own scale. For one 0.3 is a good match, and for another any two texts give 0.7.

This is so because the vectors of many networks point roughly the same way, and all the cosines come out high. If the mean of all the vectors is subtracted from each, the differences become visible.

So compare the values only within one network. For a threshold take a hundred pairs of your own texts, note which are really alike and see where the border runs.

## Where it is used

| Task | What is compared |
|---|---|
| Search by meaning | a question and documents |
| Recommendations | a person’s taste and a film |
| Removing duplicates | two news items or two pictures |
| Checking a face | a photo from a camera and a photo in a passport |

If all vectors are brought to a length of 1 beforehand, the cosine becomes simply the sum of products from the top of the formula. That is what many [vector databases](/glossary/vector-database/) do, because it is faster this way.

How a network turns words and texts into such lists is explained on the page about [embeddings](/glossary/embedding/).
