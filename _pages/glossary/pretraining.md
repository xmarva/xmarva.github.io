---
layout: term
permalink: /glossary/pretraining/
term: pretraining
title: "Pretraining"
aka: "Pre-training, base model training"
seo_title: "Pretraining, how a language model learns from raw text"
seo_description: "What pretraining of a language model is, why it needs no labelled data, how text turns into exercises and what comes after it. With a model trained in Python."
answer: "Pretraining is the first and longest stage in the life of a language model. The model reads an enormous amount of text and at every place predicts what comes next. The right answer is always there, in the text itself, so nobody has to prepare it. In this way the model learns spelling, grammar, facts and ways of reasoning. The result can continue any text, but it doesn’t yet know how to answer questions like an assistant."
draw:
  label: "The error of a small model that reads Python’s manual. 4.95 at the start, 1.96 after 100 steps, 1.26 after 300 and 1.09 after 1,000."
  rows:
    - { name: "at the start", width: 100, text: "4.95", rest: true }
    - { name: "100 steps", width: 40, text: "1.96" }
    - { name: "300 steps", width: 25, text: "1.26" }
    - { name: "1,000 steps", width: 22, text: "1.09" }
  note: "How the error falls while a small model reads Python’s manual and predicts the next character. The smaller the error, the more probability it gave to the character that really came next."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "How the pretraining of large models works and what it costs"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "A model pretrained on nothing but chess games"
sources:
  - "Hoffmann, J., Borgeaud, S., Mensch, A., et al. (2022). [Training compute-optimal large language models](https://arxiv.org/abs/2203.15556). NeurIPS."
  - "Grattafiori, A., Dubey, A., Jauhri, A., et al. (2024). [The Llama 3 herd of models](https://arxiv.org/abs/2407.21783). arXiv."
  - "Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). OpenAI."
near: [supervised-fine-tuning, fine-tuning, masked-language-modelling, cross-entropy]
og_image: https://modelsofmind.com/assets/img/glossary/card-pretraining.png
og_image_alt: "Pretraining, how a language model learns from raw text"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## An exercise made from any text

Take the sentence *The cat sat on the mat* and hide its end. What comes after *The cat sat on the*? The model gives probabilities to all possible continuations, then sees the real one, and its weights, the numbers it computes with, are corrected a little so that next time the right word gets more.

Every place in a text gives such an exercise. A book of a hundred thousand words is a hundred thousand exercises, and no teacher is needed to check them. This is called self-supervised learning.

## A model that learns to write from nothing

Let us take a small model and Python’s manual, 550 thousand characters. It is a recurrent neural network, a program that learns from examples. It reads a text character by character and keeps a summary of what it has read. At each place it predicts the next character. One step is one correction of its weights. At steps 0, 100, 300 and 1,000 we ask it to write sixty characters itself.

```python
import torch
from pydoc_data.topics import topics  # the manual that comes with Python
from torch import nn

text = " ".join(" ".join(topics.values()).split())
letters = sorted(set(text))
data = torch.tensor([letters.index(c) for c in text])
print(f"{len(text):,} characters")

class Model(nn.Module):  # reads character by character, guesses the next one
    def __init__(self):
        super().__init__()
        self.vectors = nn.Embedding(len(letters), 64)
        self.memory = nn.GRU(64, 256, batch_first=True)
        self.scores = nn.Linear(256, len(letters))

    def forward(self, ids, state=None):
        out, state = self.memory(self.vectors(ids), state)
        return self.scores(out), state

def write(model, count=60):
    ids, state, result = data[:1].view(1, 1), None, ""
    for _ in range(count):
        scores, state = model(ids, state)
        ids = torch.multinomial((scores[0, -1] / 0.7).softmax(dim=-1), 1).view(1, 1)
        result += letters[ids]
    return result

torch.manual_seed(0)
model = Model()
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
for step in range(1001):
    starts = torch.randint(0, len(data) - 101, (32,))
    part = torch.stack([data[s:s + 101] for s in starts])
    scores, _ = model(part[:, :-1])
    loss = nn.functional.cross_entropy(scores.flatten(0, 1), part[:, 1:].flatten())
    if step in (0, 100, 300, 1000):
        with torch.no_grad():
            print(f"step {step:4}  error {loss:.2f}  {write(model)}")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

<pre class="gl-out gl-told" markdown="0"><code>550,396 characters
step    0  error 4.95   &amp;WFﬁसሴU!⁻٩XCtᶻ5t—٣*%⁻Oﬁ*t5µᵗ–ß١jlBiNⁿ,Nᵒ٦n=j41ₙ[O.ˡ٠n”B3'3u
step  100  error 1.96  ‘”– resel0, be the varion the use ay the the tule and to tre
step  300  error 1.26  he the the buals the dictionary betron’s context found to th
step 1000  error 1.09  he subject can be used with the corresponding operands of co</code></pre>

In each line there is the number of the step, the error and what the model wrote. The error is [cross-entropy](/glossary/cross-entropy/), which gets smaller as the model gives more probability to the right character.

At first it prints random signs. After 100 steps there are spaces in the right places and short words such as *the* and *to*. After 300 steps *dictionary* appears. After 1,000 steps there is a phrase in the style of the manual, *can be used with the corresponding operands of*. The manual itself has no such phrase, the model put it together. Nobody told the model what a word is.

The program runs for about a minute. Large models do the same, only on a huge scale.

## The scale

GPT-2 in 2019 learned from 40 GB of text. The largest Llama 3.1, in 2024, read 15.6 trillion tokens, that is, words and pieces of words. A person who reads four words a second without sleep would need about a hundred thousand years for this.

Most of the text comes from the web, and it has to be cleaned. Repeated pages, advertisements and spam are removed, because the model learns from them too.

A larger model needs more text, and for some time models grew faster than the amount of text they were given. In 2022 researchers from DeepMind trained Chinchilla, a model four times smaller than their previous one, Gopher, on several times more text. It did better than Gopher, which had been given too little text for its size.

## What comes out and what comes next

The result of pretraining is called a base model. It continues a text and doesn’t converse. If you ask it *What is the capital of Germany?*, it may answer with another question, as if it were continuing a list of them.

To make an assistant, the model is shown examples of good answers, which is called [supervised fine-tuning](/glossary/supervised-fine-tuning/), and then trained on people’s preferences, when a person compares two answers and chooses the better one. One such method is [RLHF](/glossary/rlhf/). These stages use much less text, but they rely on everything that was learned in the first one.

For the same reason a finished base model is worth taking even if your task is small. In [our lesson](/blog/2026/transformer-architectures-01-bert/#8-fine-tuning-and-what-pre-training-is-worth) one can see what a model loses if it starts without pretraining.
