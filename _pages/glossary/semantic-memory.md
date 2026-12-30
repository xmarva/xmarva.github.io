---
layout: term
permalink: /glossary/semantic-memory/
term: semantic-memory
title: "Semantic memory"
aka: "Knowledge of the world"
seo_title: "Semantic memory, how the brain stores knowledge"
seo_description: "Semantic memory keeps what words mean and what things are. A tree of knowledge in Python, a man who forgot what sheep are, and a map of words in the brain."
answer: "Semantic memory is memory of what words mean, what things are and how the world works. You know that a canary sings but don’t remember when you learned it. This is what distinguishes it from memory of events. Knowledge is spread over the cortex, and concepts close in meaning lie close to one another."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "What the memory of the brain has in common with that of a network"
sources:
  - "Collins, A. M., & Quillian, M. R. (1969). [Retrieval time from semantic memory](https://doi.org/10.1016/S0022-5371(69)80069-1). Journal of Verbal Learning and Verbal Behavior, 8(2), 240–247."
  - "Vargha-Khadem, F., Gadian, D. G., Watkins, K. E., et al. (1997). [Differential effects of early hippocampal pathology on episodic and semantic memory](https://doi.org/10.1126/science.277.5324.376). Science, 277(5324), 376–380."
  - "Patterson, K., Nestor, P. J., & Rogers, T. T. (2007). [Where do you know what you know? The representation of semantic knowledge in the human brain](https://doi.org/10.1038/nrn2277). Nature Reviews Neuroscience, 8(12), 976–987."
  - "Huth, A. G., de Heer, W. A., Griffiths, T. L., et al. (2016). [Natural speech reveals the semantic maps that tile human cerebral cortex](https://doi.org/10.1038/nature17637). Nature, 532(7600), 453–458."
near: [episodic-memory, embedding, encoding-model, language-network]
og_image: https://modelsofmind.com/assets/img/glossary/card-semantic-memory.png
og_image_alt: "Semantic memory, how the brain stores knowledge"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/semantic-memory.liquid %}

## You know it but don’t remember when

The capital of Japan is Tokyo. You know this, but you hardly remember the day when you first heard it. The event has gone, and the knowledge has stayed.

There are people whose memory of events is damaged while their knowledge is almost untouched. In 1997 Faraneh Vargha-Khadem described three young people whose [hippocampus](/glossary/hippocampus/) had been damaged in childhood. They couldn’t say what had happened in the morning or find their way. Yet they went to ordinary schools and learned to read and to write, and they learned facts nearly as well as other children.

## A tree of knowledge

In 1969 Allan Collins and Ross Quillian suggested storing knowledge as a tree. That a bird flies needn’t be written down for every bird. It is enough to write it once.

```python
is_a = {"canary": "bird", "bird": "animal"}
facts = {"canary": {"sings", "is yellow"}, "bird": {"has wings", "can fly"}, "animal": {"breathes", "eats"}}

def steps(thing, fact):
    """How many links one has to climb to find the fact."""
    n = 0
    while fact not in facts[thing]:
        thing, n = is_a[thing], n + 1
    return n

for fact in ("sings", "can fly", "breathes"):
    print(f"A canary {fact:9s} steps up the tree: {steps('canary', fact)}")
```

<pre class="gl-out" markdown="0"><code>A canary sings     steps up the tree: 0
A canary can fly   steps up the tree: 1
A canary breathes  steps up the tree: 2</code></pre>

They asked people to answer as quickly as possible whether such sentences were true. With each step up the tree the answer took a little longer, by less than a tenth of a second.

Later it turned out that a tree isn’t enough. People are quicker to agree that a robin is a bird than that a penguin is one, though both are one step away. We remember typical examples better. So scientists now speak of a network, in which links have different strengths.

## When knowledge fades

In people with semantic dementia this memory goes little by little. One such man was in the car with his wife on a country road they rarely took, and he reminded her where to turn. Then he pointed at the sheep in a field and asked her, “What are those things?”

First rare concepts disappear, then the differences between common ones. A patient may call both a zebra and a goat a horse, and later simply “an animal”.

## Words on the cortex

In 2016 Alexander Huth and Jack Gallant’s laboratory let people listen to stories for hours in a scanner. For each small piece of the cortex they found out which words it responds to. The result was a map. In one place numbers live, in another words about people, in a third words about places. The maps of different people were alike.

This map was built with the help of vectors in which words with close meanings have close numbers. They are called [embeddings](/glossary/embedding/). Language models keep their knowledge in a similar way, though nobody has placed it there on purpose.
