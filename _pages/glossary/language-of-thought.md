---
layout: term
permalink: /glossary/language-of-thought/
term: language-of-thought
title: "Language of thought"
aka: "Mentalese, language of thought hypothesis"
seo_title: "Language of thought, do we think in sentences"
seo_description: "The language of thought is Jerry Fodor’s idea that thoughts are built like sentences, from parts and by rules. Arguments for and against, and a Python example."
answer: "The language of thought is the idea that thoughts are built like sentences. There are small parts in them, such as John, Mary and loves, and rules by which the parts are put together. The philosopher Jerry Fodor set out the idea in 1975, and this inner language is often called Mentalese. It isn’t English or Russian, and an animal or a baby could have it before any words. The idea explains why a person who can think that John loves Mary can also think that Mary loves John."
draw:
  label: "Share of new commands carried out correctly by neural networks in the test SCAN. 99.8 percent when the commands were like the ones in training, 1.2 percent when the word “jump” had to be put into new combinations."
  rows:
    - { name: "familiar kind", width: 99.8, text: "99.8%", rest: true }
    - { name: "new mixture", width: 1.2, text: "1.2%" }
  note: "In 2018 neural networks learned commands such as “jump twice and walk left”. On commands of a familiar kind they made almost no mistakes. When the word “jump”, which they had seen only by itself, had to be put into new combinations, they were almost always wrong."
lessons:
  - url: /blog/2025/minds-as-computers/
    why: "The dispute about whether the mind is a computer, with a small logic machine"
sources:
  - "Fodor, J. A. (1975). [The language of thought](https://archive.org/details/languageofthough0000fodo). Harvard University Press."
  - "Fodor, J. A., & Pylyshyn, Z. W. (1988). [Connectionism and cognitive architecture: a critical analysis](https://doi.org/10.1016/0010-0277%2888%2990031-5). Cognition, 28(1–2), 3–71."
  - "Lake, B. M., & Baroni, M. (2018). [Generalization without systematicity: on the compositional skills of sequence-to-sequence recurrent networks](https://proceedings.mlr.press/v80/lake18a.html). ICML."
  - "Lake, B. M., & Baroni, M. (2023). [Human-like systematic generalization through a meta-learning neural network](https://doi.org/10.1038/s41586-023-06668-3). Nature, 623, 115–121."
near: [physical-symbol-system, symbol-grounding, marrs-levels, language-network]
og_image: https://modelsofmind.com/assets/img/glossary/card-language-of-thought.png
og_image_alt: "Language of thought, do we think in sentences"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Two arguments for it

**We can turn a thought round.** If someone understands “John loves Mary”, they will surely understand “Mary loves John”. It would be strange to meet a person who had learned only the first. If a thought is made of parts, this is easy to explain, since the parts are the same and only their places have changed.

**There is no end to thoughts.** From a few words and rules one can build as many sentences as one likes, including those that nobody has ever said. In the same way we can think of something for the first time in our lives.

## Reasoning by shape

Another question interested Fodor too. How can a thought cause another thought if a brain is made of matter, and matter doesn’t understand meaning? The answer was suggested by logic. A rule may look only at the shape of the phrases and still lead from truth to truth.

Let us check this with made-up words. Nobody knows what a blicket is, but we can still draw a conclusion.

```python
from itertools import product

facts = {("every", "blicket", "dax"), ("is", "Rex", "blicket")}      # made-up words, so the meaning can't help
print("every blicket is a dax, Rex is a blicket")
for a, b in product(facts, facts):
    if a[0] == "every" and b[0] == "is" and b[2] == a[1]:              # the rule looks only at the shape
        print("so", b[1], "is a", a[2])

names, verbs = ["John", "Mary", "Anna"], ["loves", "fears"]
thoughts = [f"{a} {v} {b}" for a, v, b in product(names, verbs, names) if a != b]
print("\nthoughts from 5 words:", len(thoughts), "  for example", thoughts[0] + ", " + thoughts[4])
for depth in range(1, 4):
    thoughts = [f"{name} knows that {t}" for name in names for t in thoughts]
    print(f"with {depth} x 'knows that':", len(thoughts))
print("one of them:", thoughts[100])
```

<pre class="gl-out" markdown="0"><code>every blicket is a dax, Rex is a blicket
so Rex is a dax

thoughts from 5 words: 12   for example John loves Mary, Mary loves John
with 1 x 'knows that': 36
with 2 x 'knows that': 108
with 3 x 'knows that': 324
one of them: John knows that Anna knows that Anna knows that Mary loves John</code></pre>

The rule looks only at where the words stand and gets that Rex is a dax. The second part shows how thoughts multiply. From five words there are 12 thoughts, and if “so-and-so knows that” may be added in front with any of the three names, after three times there are already 324.

## The dispute with neural networks

In 1988 Fodor and Zenon Pylyshyn used the first argument against neural networks. A network remembers links between examples, they said, and nothing in it makes sure that it will understand the turned-round sentence.

This was argued about for thirty years. In 2018 Brenden Lake and Marco Baroni gave networks simple commands such as “jump twice and walk left”. On new commands of a familiar kind the networks were right in 99.8% of cases. Then the word “jump” was shown in training only by itself, and it had to be put into familiar phrases. The result fell to 1.2%. A person would do it at once.

In 2023 the same authors trained a network on many small tasks of this kind, each with its own rules, and it began to do as well as people. So a network can learn to put parts together, though it isn’t born with this skill. Much longer phrases were still too hard for it.

## What is said against it

- **Not all thinking is like sentences.** To compare two shapes, people turn them round in the mind like pictures, and the further one has to turn, the longer it takes.
- **Where the language came from is unclear.** Fodor believed that most simple concepts are inborn. Hardly anyone agrees that a person is born with the concept of a carburettor.
- **No one has seen it in the brain.** There is evidence that the brain treats the one who acts and the one acted on differently, but it is far from sentences of an inner language.

This idea is a neighbour of the [physical symbol system](/glossary/physical-symbol-system/), according to which any intelligence is work with symbols.
