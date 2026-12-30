---
layout: term
permalink: /glossary/cross-encoder/
term: cross-encoder
title: "Cross-encoder"
aka: "Reranker model"
seo_title: "Cross-encoder, reading a question and a text together"
seo_description: "A cross-encoder reads a question together with a document and scores how well they match. Why it is more exact than comparing vectors and why it is slow."
answer: "A cross-encoder is a neural network that reads a question and a document together, as one text, and gives a score of how well the document answers the question. Every word of the question can be matched with every word of the document, so such a network notices who did what to whom. But nothing can be calculated in advance. For each new question the network has to read every document again, so it is given only a few dozen of the best ones."
draw:
  label: "What the two kinds of networks read. A cross-encoder reads the question and the text in one run. A bi-encoder reads them in two separate runs."
  cells:
    - { name: "cross-encoder", cells: ["+question + text"] }
    - { name: "bi-encoder, 1", cells: ["-question"] }
    - { name: "bi-encoder, 2", cells: ["-text"] }
  note: "A cross-encoder gets the question and the text in one run and can match their words. A bi-encoder reads them one at a time, and only two finished lists of numbers are compared."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "How a cross-encoder works inside and what it added to a search over papers"
sources:
  - "Nogueira, R., & Cho, K. (2019). [Passage re-ranking with BERT](https://arxiv.org/abs/1901.04085). arXiv."
near: [reranking, bi-encoder, colbert, bert]
og_image: https://modelsofmind.com/assets/img/glossary/card-cross-encoder.png
og_image_alt: "Cross-encoder, reading a question and a text together"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Who bit whom

Here are four texts and the question “Which team did the dog bite?” The first two texts consist of the same words in a different order, but only the first answers the question.

There is a way to get a score without any special network. We take the small language model GPT-2 and look how probable the question seems to it after each text. The better the text prepares it for the question, the higher the score.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def score(question, text):                     # how well the text prepares the model for the question
    start = tokenizer(text + "\nQuestion:", return_tensors="pt").input_ids
    end = tokenizer(" " + question, return_tensors="pt").input_ids
    with torch.no_grad():
        logits = model(torch.cat([start, end], 1)).logits[0, start.shape[1] - 1:-1]
    return logits.log_softmax(-1).gather(1, end[0, :, None]).mean().item()

question = "Which team did the dog bite?"
texts = ["The dog bit a player of the red team.", "A player of the red team bit the dog.",
         "The red team bought a dog.", "The train to Boston leaves at nine."]
for s, text in sorted(((score(question, t), t) for t in texts), reverse=True):
    print(f"{s:.2f}  {text}")
```

<pre class="gl-out" markdown="0"><code>-2.41  The dog bit a player of the red team.
-3.24  A player of the red team bit the dog.
-3.46  The red team bought a dog.
-5.06  The train to Boston leaves at nine.</code></pre>

The number is the mean logarithm of the probability of the words of the question. It is always below zero, and the closer to zero, the better. The first place was taken by the right text, −2.41. The one in which the player bit the dog got −3.24. Still lower are the red team that bought a dog, −3.46, and the train to Boston, −5.06. The model saw the order of the words, because it read everything together.

A search by common words wouldn’t tell these two texts apart, they have the same words.

## How a real one is built

Usually it is made from BERT, a network that reads a text in both directions. The question and the document are glued together with a special mark between them, and at the end stands one number, the score. The network is taught on pairs in which people marked whether the text answers the question. A well-known collection of this kind is MS MARCO, real questions to the Bing search engine.

Rodrigo Nogueira and Kyunghyun Cho did this in 2019. Their cross-encoder improved the best result on MS MARCO by 27%, and after that such networks spread through search engines.

## Why it can’t search by itself

A [bi-encoder](/glossary/bi-encoder/) reads the documents once and then compares ready vectors. A cross-encoder has nothing ready. In our lesson one pair took about 2.6 thousandths of a second on a graphics card. Fifty documents are 0.13 seconds, and all 57,986 papers would be about two and a half minutes for every question.

So first a quick search picks a few dozen documents, and the cross-encoder only puts them in order. In the lesson this raised the share of questions with the right paper among the first five from 42 to 54%. This second step is called [reranking](/glossary/reranking/).

## When to take it

It is worth it when an exact answer is worth waiting an extra tenth of a second for, for example in a search over laws or instructions, or before passing the documents to a language model.

A cross-encoder scores as it was taught. One trained on questions to a search engine may work worse on program code or medical records. Check it on your own questions before relying on it.
