---
layout: term
permalink: /glossary/colbert/
term: colbert
title: "ColBERT"
aka: "Late interaction, MaxSim"
seo_title: "ColBERT, a search with a vector for every word"
seo_description: "ColBERT keeps a vector for every word of a document and finds the best partner for each word of the question. How MaxSim is calculated and what memory it needs."
answer: "ColBERT is a way of search by meaning in which every word of a document gets its own vector, a list of numbers. Usually there is one vector for the whole text. When a question arrives, for each of its words the most similar word of the document is found, and these similarities are added up. So the search sees details that get lost in one common vector, and the vectors of the documents can still be calculated in advance, before any question. The price is memory, there are a hundred times more vectors."
draw:
  label: "Partners that the words of the question cheap flights to Rome found in the text Low prices on plane tickets to Rome. cheap and Low 0.63, flights and plane 0.76, to and to 0.93, Rome and Rome 0.98."
  rows:
    - { name: "cheap → Low", width: 63, text: "0.63", rest: true }
    - { name: "flights → plane", width: 76, text: "0.76" }
    - { name: "to → to", width: 93, text: "0.93", rest: true }
    - { name: "Rome → Rome", width: 98, text: "0.98" }
  note: "Which words of the text “Low prices on plane tickets to Rome” turned out to be most similar to the words of the question “cheap flights to Rome”. The sum of the four numbers is the score of the text, 3.31 (the numbers shown are rounded)."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "How ColBERT searches 58,000 papers and how much memory it needs"
sources:
  - "Khattab, O., & Zaharia, M. (2020). [ColBERT: efficient and effective passage search via contextualized late interaction over BERT](https://arxiv.org/abs/2004.12832). SIGIR."
  - "Santhanam, K., Khattab, O., Saad-Falcon, J., Potts, C., & Zaharia, M. (2021). [ColBERTv2: effective and efficient retrieval via lightweight late interaction](https://arxiv.org/abs/2112.01488). NAACL 2022."
near: [bi-encoder, cross-encoder, cosine-similarity, vector-index]
og_image: https://modelsofmind.com/assets/img/glossary/card-colbert.png
og_image_alt: "ColBERT, a search with a vector for every word"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How the score is calculated

$$S(q, d) = \sum_{i \in q} \max_{j \in d} \cos(q_i, d_j)$$

Here $$S$$ is the score of the document, $$q$$ is the question, $$d$$ is a document, $$q_i$$ is the vector of word number $$i$$ in the question, and $$d_j$$ is the vector of word $$j$$ in the document. The [cosine](/glossary/cosine-similarity/) shows how alike they are, and for vectors that point the same way it is 1. For each word of the question the largest cosine is taken (*max*), and then all of them are added up. This is called MaxSim.

Let us calculate it for the question “cheap flights to Rome” and three texts. For the vectors we took a part of a translation network, the part that reads a sentence and makes a vector for every word with its neighbours taken into account.

```python
import torch
from transformers import AutoTokenizer, MarianMTModel

name = "Helsinki-NLP/opus-mt-en-ru"
tokenizer, encoder = AutoTokenizer.from_pretrained(name), MarianMTModel.from_pretrained(name).get_encoder().eval()

def words(text):                                          # a vector for every token
    ids = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        v = encoder(**ids).last_hidden_state[0, :-1]
    return tokenizer.convert_ids_to_tokens(ids.input_ids[0])[:-1], torch.nn.functional.normalize(v, dim=-1)

tokens, Q = words("cheap flights to Rome")
for text in ("Low prices on plane tickets to Rome", "The history of ancient Rome", "Cheap shoes in the city centre"):
    names, D = words(text)
    best, place = (Q @ D.T).max(dim=1)                    # the best partner for every word of the question
    print(f"{best.sum():.2f}  {text}")
    print("      " + ", ".join(f"{t.strip('▁')}→{names[p].strip('▁')} {s:.2f}" for t, p, s in zip(tokens, place, best)))
```

<pre class="gl-out" markdown="0"><code>3.31  Low prices on plane tickets to Rome
      cheap→Low 0.63, flights→plane 0.76, to→to 0.93, Rome→Rome 0.98
2.31  The history of ancient Rome
      cheap→ancient 0.42, flights→of 0.45, to→of 0.55, Rome→Rome 0.90
2.28  Cheap shoes in the city centre
      cheap→Che 0.69, flights→in 0.46, to→in 0.66, Rome→city 0.48</code></pre>

After the sum of each text there are the pairs. In the first *cheap* found *Low*, and *flights* found *plane*, though the words are different. In the second only *Rome* is similar. In the third there is the word *Cheap*, cut by the program into pieces, so *Che* is seen, but there are no flights and no Rome. The right text got the highest score.

## Between two extremes

| | What is stored for a document | Usual accuracy | Speed |
|---|---|---|---|
| [Bi-encoder](/glossary/bi-encoder/) | one vector | lower | very fast |
| ColBERT | a vector for every word | in between | fast |
| [Cross-encoder](/glossary/cross-encoder/) | nothing, it reads anew each time | higher | slow |

A bi-encoder compares a question and a document only when each has been squeezed into a single vector. A cross-encoder is a network that reads the question and the document together, as one text, so it matches their words from the very beginning. In ColBERT the words meet at the very end, when all the vectors are ready, so the method is called late interaction.

The name is made of *contextualized late interaction over BERT*. BERT is a neural network that reads a text and makes a vector for every word, and in ColBERT it was trained for search. Omar Khattab and Matei Zaharia of Stanford proposed it in 2020.

## What it costs

In our lesson 57,986 papers became almost 8 million vectors, about 138 per paper. They took 2 GB, while a simple model with one vector per paper took 45 MB. We stored the vectors uncompressed. The second version of the method, ColBERTv2, can make them 6–10 times smaller.

As for quality, ColBERTv2 had the right paper among the first five for 47% of the questions. An ordinary bi-encoder had 42%, and after ten minutes of extra training on these papers it had 51%. We didn’t train ColBERTv2 on them. So before paying for memory, try a simple model tuned to your texts.

## When to use it

ColBERT is good for exact questions with several conditions, for example “a red waterproof jacket for a child”. Each condition finds its own word. It also shows why a document was found, because the pairs of words can be seen.

A similar idea works for pictures of pages. Each small part of a page gets its own vector, and a question finds the right place in a table or a drawing.
