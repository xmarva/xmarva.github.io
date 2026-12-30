---
layout: term
permalink: /glossary/linear-probe/
term: linear-probe
title: "Linear probe"
aka: "Probing, diagnostic classifier"
seo_title: "Linear probe, what is written in the layers of a model"
seo_description: "How a simple classifier shows what a language model has worked out at each layer, a test on GPT-2 with code, and how to check that the probe can be trusted."
answer: "A linear probe is a way to find out what a neural network keeps in its numbers. One takes the numbers from a chosen layer of the network and trains a classifier, a very simple program that learns from examples to tell two cases apart. It has to find out some property from these numbers, for example whether the subject of a sentence is plural. If it is right on new examples, the property can be read from these numbers. The network itself doesn’t change."
draw:
  label: "How often a probe is right about GPT-2. Before the first layer 51%, after layer 4 85%, after layer 8 98%, after layer 12 100%."
  rows:
    - { name: "before layer 1", width: 51, text: "51%", rest: true }
    - { name: "after layer 4", width: 85, text: "85%" }
    - { name: "after layer 8", width: 98, text: "98%" }
    - { name: "after layer 12", width: 100, text: "100%" }
  note: "The language model GPT-2 has read <em>The keys near the door</em>. From the numbers of the last word, <em>door</em>, a probe has to tell whether the first noun was <em>key</em> or <em>keys</em>. There are two answers, so 50% is the same as guessing."
lessons:
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "A probe that finds a chessboard inside a language model"
sources:
  - "Alain, G., & Bengio, Y. (2016). [Understanding intermediate layers using linear classifier probes](https://arxiv.org/abs/1610.01644). arXiv."
  - "Hewitt, J., & Liang, P. (2019). [Designing and interpreting probes with control tasks](https://arxiv.org/abs/1909.03368). EMNLP."
  - "Gurnee, W., & Tegmark, M. (2023). [Language models represent space and time](https://arxiv.org/abs/2310.02207). arXiv."
  - "Karvonen, A. (2024). [Emergent world models and latent variable estimation in chess-playing language models](https://arxiv.org/abs/2403.15498). arXiv."
near: [logit-lens, residual-connection, embedding, gpt]
og_image: https://modelsofmind.com/assets/img/glossary/card-linear-probe.png
og_image_alt: "Linear probe, what is written in the layers of a model"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How it works

A neural network processes a text in steps, called layers. After each of them every word is described by a vector, a list of numbers. In GPT-2 each vector has 768 numbers, and one can’t see by eye what they mean.

A probe has weights of its own, numbers that it learns, one for each number in the vector. It multiplies the numbers by them, adds everything up and turns the sum into a probability.

$$p = \sigma(w \cdot h + b)$$

Here $$p$$ is the probability that the answer is yes, for example that the noun is plural, $$h$$ is the vector, $$w$$ are the weights of the probe, $$b$$ is one more number it has learned, and the function $$\sigma$$ turns any number into a probability between 0 and 1.

Such a classifier is called linear, because all it can do is multiply and add. This is done on purpose. A complicated classifier could work out the answer by itself, and we want to know whether the network has already done so.

## A check on GPT-2

Take the beginning of a sentence, *The keys near the door*. The next word will be a verb, *is* or *are*, and it depends on the first noun, *key* or *keys*. The last word, *door*, says nothing about this. GPT-2 has to bring the information over from the beginning.

We take the vector of the last word after every second layer and train a probe to tell whether the first noun was plural. The nouns in the test sentences are different from the ones it learned from.

```python
import itertools
import random
import torch
from sklearn.linear_model import LogisticRegression
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
nouns = """key door book cat dog picture letter car tree lamp student teacher window
ship road bird table shirt song river garden phone cup king girl boy friend doctor
horse house wall farm bridge castle camera judge""".split()
random.seed(0)
random.shuffle(nouns)

def sentences(nouns, count):  # a text, and is its first noun plural
    rows = []
    for first, second in itertools.permutations(nouns, 2):
        for plural, other in itertools.product((0, 1), (0, 1)):
            link = random.choice(["near", "behind", "with", "from", "for", "beside"])
            rows.append((f"The {first}{'s' * plural} {link} the {second}{'s' * other}",
                         plural))
    return random.sample(rows, count)

def last_vectors(rows):  # the vector of the last word after every layer
    ids = tokenizer([text for text, _ in rows], return_tensors="pt").input_ids
    with torch.no_grad():
        states = gpt2(ids, output_hidden_states=True).hidden_states
    return [state[:, -1] for state in states]

train, test = sentences(nouns[:20], 900), sentences(nouns[20:], 300)
seen, unseen = last_vectors(train), last_vectors(test)
answers, right = [plural for _, plural in train], [plural for _, plural in test]
shuffled = random.sample(answers, len(answers))

for layer in range(0, 13, 2):
    mean, spread = seen[layer].mean(dim=0), seen[layer].std(dim=0) + 1e-5
    x, y = (seen[layer] - mean) / spread, (unseen[layer] - mean) / spread
    scores = [LogisticRegression(C=0.01, max_iter=300).fit(x, labels).score(y, right)
              for labels in (answers, shuffled)]
    print(f"layer {layer:2}  real {scores[0]:4.0%}  shuffled {scores[1]:4.0%}")
```

<pre class="gl-out" markdown="0"><code>layer  0  real  51%  shuffled  51%
layer  2  real  63%  shuffled  53%
layer  4  real  85%  shuffled  54%
layer  6  real  96%  shuffled  53%
layer  8  real  98%  shuffled  54%
layer 10  real 100%  shuffled  53%
layer 12  real 100%  shuffled  53%</code></pre>

The column *real* shows how often the probe is right. Before the first layer (*layer 0*) it is only guessing and gets 51%. After layer 4 it is right in 85% of cases, after layer 10 it makes one mistake in 300 sentences, and after layer 12 none. So in the first half of its layers GPT-2 passes on to the last word whether there was one key or several.

The column *shuffled* is a check. Another probe of this kind learned from answers that had been mixed up at random, so there was nothing to learn from them. It gets 51 to 54%, as it should. If it had scored much more, there would be a mistake in the experiment.

## What has been found this way

In 2023 Wes Gurnee and Max Tegmark studied Llama 2. From its vectors for the names of places, historical figures and works of art, probes could tell where the place is on the map and what time the person or the work belongs to.

In 2024 Adam Karvonen trained a language model on records of chess games, that is, on text such as *1.e4 e5 2.Nf3*. A probe could tell from its vectors which piece stands on each square, with an accuracy above 99%. Nobody had shown the model a board. In our [lesson about GPT](/blog/2026/transformer-architectures-04-gpt/#11-where-is-the-board) you can repeat this experiment.

## What it doesn’t prove

A probe shows that the information is there. Whether the model uses it is another question. To find out, one changes the vector so that the probe gives the opposite answer, and looks at whether the model’s own answers change.

The opposite result needs care too. If a probe finds nothing, the information may still be there, written in a more complicated way.

A probe can also learn the examples by heart. In 2019 John Hewitt and Percy Liang proposed a check for this. The probe is given a second task in which every word has a random answer. A probe that does well on it too is simply remembering words, and its success on the first task says little about the model.

Another way to look inside a model is the [logit lens](/glossary/logit-lens/). It needs no training and shows which word the model would say after each layer.
