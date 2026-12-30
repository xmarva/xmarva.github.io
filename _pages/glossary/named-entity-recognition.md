---
layout: term
permalink: /glossary/named-entity-recognition/
term: named-entity-recognition
title: "Named entity recognition"
aka: "NER, entity extraction"
seo_title: "Named entity recognition, finding names in a text"
seo_description: "Named entity recognition finds people, places, companies and dates in a text. How BIO labels work, how names are hidden, and when a pattern is enough."
answer: "Named entity recognition is a task in which a program finds names and other key details, such as dates, in a text and says what kind each one is. It marks people, companies, cities, dates, account numbers. This is used to hide personal data before a document is passed on, to fill in a table from a contract or to gather news about one company. A neural network does it by giving a label to every word, for example “the beginning of a person’s name” or “not a name”."
draw:
  label: "Labels for the words Maria Lopez moved to New York. The beginning of a person, its continuation, nothing, nothing, the beginning of a place, its continuation."
  cells:
    - { name: "Maria", cells: ["+B-PERSON"] }
    - { name: "Lopez", cells: ["+I-PERSON"] }
    - { name: "moved", cells: ["-O"] }
    - { name: "to", cells: ["-O"] }
    - { name: "New", cells: ["+B-PLACE"] }
    - { name: "York", cells: ["+I-PLACE"] }
  note: "A label for each word. B stands for the beginning of a name (begin), I for its continuation (inside) and O for a word outside any name (outside)."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "How a network is trained to find personal data in financial documents"
sources:
  - "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2018). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). NAACL 2019."
near: [bert, f1, fine-tuning, token]
og_image: https://modelsofmind.com/assets/img/glossary/card-named-entity-recognition.png
og_image_alt: "Named entity recognition, finding names in a text"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## A label for every word

Names often consist of several words, and two names may stand next to each other. So each label has two parts, where the word is in the name and what kind of name it is. This way of writing is called BIO.

- **B-** (*begin*), a name begins here.
- **I-** (*inside*), the same name goes on.
- **O** (*outside*), this word isn’t part of a name.

When every word has a label, an ordinary program puts the names together. Here the labels are written by hand, as if they came from a network.

```python
words = "Maria Lopez moved to New York and joined Green Apple in May 2024".split()
labels = "B-PERSON I-PERSON O O B-PLACE I-PLACE O O B-COMPANY I-COMPANY O B-DATE I-DATE".split()

def entities(words, labels):
    found = []
    for word, label in zip(words, labels):
        if label.startswith("B-"):
            found.append([label[2:], word])                # a new name begins
        elif label.startswith("I-") and found:
            found[-1][1] += " " + word                     # the same name goes on
    return found

def hide(words, labels, kinds):
    out = []
    for word, label in zip(words, labels):
        if label[2:] not in kinds: out.append(word)
        elif label.startswith("B-"): out.append(f"[{label[2:]}]")
    return " ".join(out)

for kind, name in entities(words, labels):
    print(f"{kind:8} {name}")
print(hide(words, labels, {"PERSON", "PLACE"}))
```

<pre class="gl-out" markdown="0"><code>PERSON   Maria Lopez
PLACE    New York
COMPANY  Green Apple
DATE     May 2024
[PERSON] moved to [PLACE] and joined Green Apple in May 2024</code></pre>

First the names that were found are printed with their kinds, and then the text in which people and places are hidden. *Green Apple* here is the name of a company. A program that looks words up in a list would take it for a fruit. A trained network looks at the neighbouring words, and after *joined* there is usually an organization.

## Why a list of names isn’t enough

Names come in endless variety, and one word may mean different things. *Washington* is a person, a city and a state. *May* is a month, a name and a verb. A person looks at the whole sentence, and so does a network such as [BERT](/glossary/bert/), which reads every word with what stands on both sides of it.

For things with a strict form a pattern is enough, and it may even be more exact. In our lesson we looked for personal data in financial documents in both ways. The documents were invented, written by a language model, and BERT was trained on 26,000 of them. The numbers are the [F1 score](/glossary/f1/), which counts both what was missed and what was marked by mistake, and 1 is the best.

| What was looked for | BERT | Patterns |
|---|---|---|
| Email addresses | 0.86 | 0.93 |
| Phone numbers | 0.90 | 0.58 |
| Dates | 0.82 | 0.45 |
| People | 0.85 | not written, names have no fixed form |

So they are often combined, patterns for emails and a network for everything else.

## How to make your own

**Use a ready-made one.** For people, places and organizations there are many free models in dozens of languages.

**Train a small one.** If the names are special, for example medicines or parts of machines, people mark several hundred documents, and BERT is trained further on them. The more documents, the better. In the lesson the F1 over all kinds was 0.53 after a hundred documents, 0.64 after 1,600 and 0.82 after 26,000.

**Ask a large language model.** Describe the kinds of names and ask it to return a list. No marked examples are needed, but it is slower and more expensive, and now and then the model changes a name while copying it. So check that each one really occurs in the text.

If personal data is hidden this way, remember that no method finds everything. In the case of medical records or bank documents a person should look through the result.
