---
layout: term
permalink: /glossary/bi-encoder/
term: bi-encoder
title: "Bi-encoder"
aka: "Sentence-BERT, SBERT, dual encoder"
seo_title: "Bi-encoder, the network behind search by meaning"
seo_description: "A bi-encoder turns a question and every document into vectors separately, so a search takes a moment. How it works, where it fails and what Sentence-BERT gave."
answer: "A bi-encoder is a neural network that reads a question and a document separately and turns each into a vector, a list of numbers. If the lists are alike, the document suits the question. The main gain is that the documents can be read once, in advance. When a question arrives, only the question has to be read, and comparing ready lists takes a fraction of a second even for tens of thousands of documents. This is how search by meaning works."
draw:
  label: "How long it takes to find the most similar pair among 10,000 sentences. 65 hours if a network reads each pair together, 5 seconds with a bi-encoder."
  rows:
    - { name: "reads pairs", width: 100, text: "65 hours", rest: true }
    - { name: "bi-encoder", width: 1, text: "5 seconds" }
  note: "How long it takes to find the most similar pair among 10,000 sentences. If a network reads both sentences together, there are 50 million pairs to go through. A bi-encoder reads each sentence once. The figures are from the article about Sentence-BERT."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "How such a network is trained to search papers"
sources:
  - "Reimers, N., & Gurevych, I. (2019). [Sentence-BERT: sentence embeddings using Siamese BERT-networks](https://arxiv.org/abs/1908.10084). EMNLP."
near: [cross-encoder, cosine-similarity, contrastive-learning, vector-index]
og_image: https://modelsofmind.com/assets/img/glossary/card-bi-encoder.png
og_image_alt: "Bi-encoder, the network behind search by meaning"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Read in advance, compare later

A search by a bi-encoder has two parts.

**In advance.** The network, called an encoder, reads every document and writes down its vector. For large libraries this may take hours, but it is done once.

**When there is a question.** The same network reads the question and makes a vector of it. Then this vector is compared with all the ready ones, usually by their [cosine](/glossary/cosine-similarity/), and the nearest are taken.

The word *bi* means two, because there are two inputs, the question and the document. Usually one and the same network reads both.

## A small search

We have six rules of a museum and three questions. For the vectors we took a part of a network that translates from English into Russian, the part that reads a sentence. The vector of a sentence is the mean of the vectors of its words.

```python
import numpy as np, torch
from transformers import AutoTokenizer, MarianMTModel

name = "Helsinki-NLP/opus-mt-en-ru"                       # we take only the half that reads
tokenizer, encoder = AutoTokenizer.from_pretrained(name), MarianMTModel.from_pretrained(name).get_encoder().eval()

def vectors(texts):
    batch = tokenizer(texts, return_tensors="pt", padding=True)
    with torch.no_grad():
        states = encoder(**batch).last_hidden_state
    mask = batch.attention_mask[..., None]
    return ((states * mask).sum(1) / mask.sum(1)).numpy()     # the mean over the words

notes = ["The museum is closed on Mondays.", "Children under seven enter free of charge.",
         "Dogs are not allowed inside the building.", "The café on the second floor opens at ten.",
         "Taking pictures with flash is forbidden.", "The last tour begins at five in the evening."]
library = vectors(notes)                                  # done once, in advance
centre = library.mean(0)
library = (library - centre) / np.linalg.norm(library - centre, axis=1, keepdims=True)

for question in ["Can I bring my puppy?", "Do I have to pay for my little son?", "Where can I drink something hot?"]:
    q = vectors([question])[0] - centre
    scores = library @ (q / np.linalg.norm(q))
    best = scores.argmax()
    print(f"{question:38} {scores[best]:.2f}  {notes[best]}")
```

<pre class="gl-out gl-told" markdown="0"><code>Can I bring my puppy?                  0.21  Dogs are not allowed inside the building.
Do I have to pay for my little son?    0.21  Children under seven enter free of charge.
Where can I drink something hot?       0.20  Taking pictures with flash is forbidden.</code></pre>

The first two questions found the right rules, though *puppy* and *dogs* are different words, and so are *little son* and *children*. The third found the wrong one, about pictures with flash, although there is a rule about the café.

The number is the cosine. Before comparing, the program subtracts the mean vector of all the rules from each vector. Without this every question and rule here get between 0.7 and 0.8, and the difference is hard to see. Our network was trained to translate, and nobody taught it to compare sentences, so it went wrong on the third question.

## Why it has to be trained for this

An ordinary language network has vectors for words, but their mean says little about whether two sentences are alike. In our lesson about search the network MiniLM, taken as it is, found almost nothing in a library of 57,986 papers. After ten minutes of training on pairs “title and abstract” it had the right paper among the first five in 32% of cases.

Such training is called [contrastive](/glossary/contrastive-learning/). The network is given pairs of texts that belong together and corrected so that their vectors come closer and the vectors of texts that don’t belong together move apart.

In 2019 Nils Reimers and Iryna Gurevych turned the well-known network BERT into a bi-encoder and called it Sentence-BERT. They trained it on pairs of sentences for which people had marked whether one follows from the other. They published ready models and a library, and search by meaning became much easier to build.

## Where it is weaker

A whole document has to fit into one list of several hundred numbers, and details get lost. “The dog bit a player” and “A player bit the dog” will have almost the same vectors.

| | Bi-encoder | [Cross-encoder](/glossary/cross-encoder/) |
|---|---|---|
| How it reads | the question and the document apart | both together |
| What is prepared in advance | all the documents | nothing |
| Speed | tens of thousands of documents in a fraction of a second | dozens a question |
| Accuracy | lower | higher |

So they are often used together. The bi-encoder quickly picks a few dozen documents, and the cross-encoder puts them in order. This is called [reranking](/glossary/reranking/).
