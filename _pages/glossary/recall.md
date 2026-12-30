---
layout: term
permalink: /glossary/recall/
term: recall
title: "Recall"
aka: "recall@k, sensitivity, completeness"
seo_title: "Recall and recall@k, how much of what you need was found"
seo_description: "Recall is the share of everything needed that a search or a model really found. What recall@k means, how it differs from precision, with an example and code."
answer: "Recall shows what share of everything that had to be found was really found. If there are four useful documents about a trip and the search showed three of them, the recall is 75%. For search it is usually calculated on the first few results and written as recall@5 or recall@10. Recall doesn’t say how much rubbish came along with the useful things. For that there is precision, the share of useful things among what was found."
draw:
  label: "Recall among the first results of a search for travel documents. First result 25%, first three 50%, first five 75%, first ten 100%."
  rows:
    - { name: "first 1", width: 25, text: "25%", rest: true }
    - { name: "first 3", width: 50, text: "50%", rest: true }
    - { name: "first 5", width: 75, text: "75%" }
    - { name: "first 10", width: 100, text: "100%" }
  note: "What share of the four useful documents is among the first one, three, five and ten results. The longer the list, the more is found, but the more has to be looked through."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "Recall@5 of sixteen ways to search among 58 thousand papers"
sources:
  - "Manning, C. D., Raghavan, P., & Schütze, H. (2008). [Introduction to information retrieval, chapter 8](https://nlp.stanford.edu/IR-book/). Cambridge University Press."
near: [f1, reranking, hybrid-search, rag]
og_image: https://modelsofmind.com/assets/img/glossary/card-recall.png
og_image_alt: "Recall and recall@k, how much of what you need was found"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Recall and precision

These two numbers answer different questions about one search.

$$\text{recall} = \frac{\text{useful found}}{\text{all useful}} \qquad \text{precision} = \frac{\text{useful found}}{\text{all found}}$$

It is easy to get one of them to 100%. Show all the documents there are, and the recall is perfect, but nobody will read them. Show the one you are most sure of, and if it is a useful one, the precision is 100%, but almost everything is lost. So the two are looked at together.

## A search before a trip

Suppose one has to find four documents, visa rules, border opening hours, customs limits and car insurance. The search gave ten results, and some of them are of no use here.

```python
useful = {"visa rules", "border opening hours", "customs limits", "car insurance"}      # what had to be found
found = ["visa rules", "best beaches", "customs limits", "hotel prices", "border opening hours",
         "weather in May", "local dishes", "night trains", "car insurance", "phone cards"]

for k in (1, 3, 5, 10):
    hits = len(useful & set(found[:k]))
    print(f"first {k:2}   recall {hits / len(useful):4.0%}   precision {hits / k:4.0%}")
```

<pre class="gl-out" markdown="0"><code>first  1   recall  25%   precision 100%
first  3   recall  50%   precision  67%
first  5   recall  75%   precision  60%
first 10   recall 100%   precision  40%</code></pre>

Among the first three results there are two useful ones out of four, the recall is 50%. The precision is 67%, because two of the three shown are useful. Among all ten there are all four, the recall is 100%, but the precision has fallen to 40%.

The number after the @ sign says how many first results were looked at. The first line of the output is recall@1, the second is recall@3.

## What matters more

**Recall matters more** where a miss is expensive. A doctor’s first check has to notice everyone who may be ill, and the healthy will be sorted out by the next one. In medicine recall is called sensitivity. In [RAG](/glossary/rag/), where a language model answers from documents that were found, recall also comes first. If the needed page isn’t found, the model will answer from memory or make something up.

**Precision matters more** where a false alarm is expensive. If a spam filter hides a letter about a job, this is worse than one advertisement in the inbox.

If one number is needed in place of two, [F1](/glossary/f1/) is used.

## How to measure your own search

1. Write down 50–100 real questions.
2. For each, find by hand the documents that hold the answer.
3. Run the search and see what share of them gets into the first five or ten. Average it over all the questions.

In our course we compared ways to search among 58 thousand scientific papers. A search by words, BM25, had a recall@5 of 0.45, that is, on average 45% of the needed papers were among the first five results. A search by meaning reached 0.51, and the two together 0.56. Without such a check one can’t know which of them is better on your own documents.
