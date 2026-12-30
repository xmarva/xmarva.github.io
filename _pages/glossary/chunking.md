---
layout: term
permalink: /glossary/chunking/
term: chunking
title: "Chunking"
aka: "Text splitting, chunk size"
seo_title: "Chunking, how to cut documents for an AI search"
seo_description: "Chunking cuts long documents into pieces so that an AI can find the right one. What size to take, why pieces overlap and what a bad cut spoils, in Python."
answer: "Chunking is the cutting of long documents into pieces so that a program can find the right one and give it to a language model. A whole book often doesn’t fit into a request to the model or costs too much, and a search over whole books is too rough. The pieces are made of several paragraphs or a few hundred words, so that each makes sense by itself. If the cut falls in the middle of a thought, the search may find only half of it, and the model will answer wrongly."
draw:
  label: "Five sentences cut into four pieces of two sentences. Neighbouring pieces share one sentence."
  cells:
    - { name: "piece 1", cells: ["+1", "+2", "-", "-", "-"] }
    - { name: "piece 2", cells: ["-", "+2", "+3", "-", "-"] }
    - { name: "piece 3", cells: ["-", "-", "+3", "+4", "-"] }
    - { name: "piece 4", cells: ["-", "-", "-", "+4", "+5"] }
  note: "A text of five sentences cut into pieces of two. Each piece begins with the last sentence of the one before it, so any two neighbouring sentences are together in some piece."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "A search over 57,986 short texts, where one text is one piece"
sources:
  - "Lewis, P., Perez, E., Piktus, A., et al. (2020). [Retrieval-augmented generation for knowledge-intensive NLP tasks](https://arxiv.org/abs/2005.11401). NeurIPS."
near: [rag, vector-database, hybrid-search, recall]
og_image: https://modelsofmind.com/assets/img/glossary/card-chunking.png
og_image_alt: "Chunking, how to cut documents for an AI search"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What it is needed for

A language model doesn’t know your documents. To answer questions about them, a program first finds a suitable passage and puts it into the request next to the question. This is called [RAG](/glossary/rag/).

The search compares the question with pieces of the documents. If a piece is an entire book, it is about everything at once and matches no question well. If it is a single line, the line may be found, but it won’t be clear what it refers to.

## A bad cut and a good one

Take a shop’s rules on returns. In the first case we cut them every 60 characters, and in the second by sentences, two in a piece, where neighbouring pieces share one. Then we ask how long the period is for a broken zip or a torn seam. The search takes the piece that has the most words in common with the question.

```python
import re

text = ("Shoes can be returned within 30 days if they have not been worn outside. "
        "Send them in the box they came in. "
        "Money goes back to the card within five days after the parcel reaches us. "
        "Gift cards and socks can not be returned at all. "
        "For a broken zip or a torn seam the period is two years, and we pay for the parcel.")

def by_letters(size):
    return [text[i:i + size] for i in range(0, len(text), size)]

def by_sentences(count, overlap):
    parts = re.split(r"(?<=\.) ", text)
    return [" ".join(parts[i:i + count]) for i in range(0, len(parts) - overlap, count - overlap)]

def find(pieces, question):                    # the piece that has the most words of the question
    words = set(re.findall(r"\w+", question.lower()))
    return max(pieces, key=lambda piece: len(words & set(re.findall(r"\w+", piece.lower()))))

question = "what is the period for a torn seam or a broken zip"
print("60 letters:   ", find(by_letters(60), question))
print("two sentences:", find(by_sentences(2, 1), question))
```

<pre class="gl-out gl-told" markdown="0"><code>60 letters:    ken zip or a torn seam the period is two years, and we pay f
two sentences: Gift cards and socks can not be returned at all. For a broken zip or a torn seam the period is two years, and we pay for the parcel.</code></pre>

The first way found *ken zip or a torn seam the period is two years, and we pay f*. The word *broken* is torn in half, and it isn’t clear what the shop pays for. The second found the whole sentence and the one before it.

## What size to take

| Piece | What happens |
|---|---|
| One or two sentences | the search is precise, but words like “it” and “there” lose their meaning |
| A few paragraphs, 200–500 words | a usual starting point |
| Several pages | everything is inside, but the needed line gets lost among the others |

Neighbouring pieces usually overlap by 10–20%, so that a thought on the border is whole in at least one of them. The pieces in our example are very small, so half of each is shared.

It is better to cut where the document itself is divided, by headings, paragraphs and list items. Tables and programs are better left whole, and if a table is too long, repeat its heading in every piece. A row of a table without its heading is only a set of numbers.

## How to give a piece its context back

A piece may say “the period was extended to three years”, and nobody will know which period. The simplest remedy is to put the title of the document and the heading of the section at the beginning of every piece. One can also ask a language model to write a sentence for each piece about where it comes from.

Another way is to search by small pieces and give the model a larger one, for example the whole section in which the small one was found.

There is no size that suits everything. Take twenty or thirty real questions, note where the answer to each lies, and check how often the search brings the right place with different sizes. This share is called [recall](/glossary/recall/).
