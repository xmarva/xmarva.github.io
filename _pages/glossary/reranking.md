---
layout: term
permalink: /glossary/reranking/
term: reranking
title: "Reranking"
aka: "Reranker, two-stage retrieval"
seo_title: "Reranking, the careful second step of a search"
seo_description: "Reranking puts the results of a quick search in a new order with a slower and more exact model. How many to rerank, what it costs and when it doesn’t help."
answer: "Reranking is the second step of a search. First a quick method goes over all the documents and picks a few dozen suitable ones. Then a slow and more exact model reads each of them together with the question and puts them in a new order. In this way the search is more exact than with the quick step alone, and the wait is a fraction of a second. If a language model answers from what was found, it is given only the first few after reranking."
draw:
  label: "Share of questions with the right paper among the first five. 42% after a quick search, 54% after reranking."
  rows:
    - { name: "quick search", width: 42, text: "42%", rest: true }
    - { name: "+ reranking", width: 54, text: "54%" }
  note: "How often the right paper was among the first five results before and after reranking. 593 questions, 57,986 papers. The quick search chose 50 papers for each question, and a small network read them again."
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "What reranking gave in a real search over papers and how much time it took"
sources:
  - "Nogueira, R., & Cho, K. (2019). [Passage re-ranking with BERT](https://arxiv.org/abs/1901.04085). arXiv."
near: [cross-encoder, hybrid-search, rag, recall]
og_image: https://modelsofmind.com/assets/img/glossary/card-reranking.png
og_image_alt: "Reranking, the careful second step of a search"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Two steps

**The first step must not lose anything.** It goes over the whole library, so it has to be fast. This is a search by words, by meaning or [both at once](/glossary/hybrid-search/). Some of the fifty results may be useless, as long as the right one is among them.

**The second step must put the best on top.** The model reads the question and each document together and gives a score. Usually it is a [cross-encoder](/glossary/cross-encoder/), a small network that was taught to do only this. A large language model can do it too, but it is slower and more expensive.

## An example

An airline has eight rules, and the question is who can cancel a flight for free. In the first step we choose the four rules that have the most words in common with the question. In the second GPT-2, a small language model, scores how well each of the four fits the question.

```python
import re, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def careful(question, text):                              # slow, reads the question and the text together
    start = tokenizer(text + "\nQuestion:", return_tensors="pt").input_ids
    end = tokenizer(" " + question, return_tensors="pt").input_ids
    with torch.no_grad():
        logits = model(torch.cat([start, end], 1)).logits[0, start.shape[1] - 1:-1]
    return logits.log_softmax(-1).gather(1, end[0, :, None]).mean().item()

words = lambda text: set(re.findall(r"\w+", text.lower()))
question = "Who can cancel a flight for free?"
library = ["A flight for a child under two is free.", "If you cancel a flight a week before, you get half of the money back.",
           "Passengers with a flexible ticket pay nothing if they cancel.", "Water is served on every flight.",
           "Bags over 20 kg cost extra.", "The airline has flown to Oslo since 1998.",
           "A seat by the window can be chosen for 10 euros.", "Pets travel in the cabin if they weigh less than 8 kg."]

first = sorted(library, key=lambda text: -len(words(question) & words(text)))[:4]      # fast, over everything
second = sorted(first, key=lambda text: -careful(question, text))                      # slow, over four texts
print("after the first step");  print("\n".join(f"  {i} {t}" for i, t in enumerate(first, 1)))
print("after reranking");       print("\n".join(f"  {i} {t}" for i, t in enumerate(second, 1)))
```

<pre class="gl-out" markdown="0"><code>after the first step
  1 A flight for a child under two is free.
  2 If you cancel a flight a week before, you get half of the money back.
  3 A seat by the window can be chosen for 10 euros.
  4 Passengers with a flexible ticket pay nothing if they cancel.
after reranking
  1 If you cancel a flight a week before, you get half of the money back.
  2 Passengers with a flexible ticket pay nothing if they cancel.
  3 A flight for a child under two is free.
  4 A seat by the window can be chosen for 10 euros.</code></pre>

The right rule is “Passengers with a flexible ticket pay nothing if they cancel”. It doesn’t contain the words *flight* and *free*, so after the first step it was last. After reranking it is second, and only another rule about cancelling stands above it. The rule about free flights for children went down.

GPT-2 is weak and wasn’t trained for this task. Special models do it better.

## How many to rerank

Time grows with the number of documents. In our lesson a small network spent about 2.6 thousandths of a second on one.

| How many are reranked | Time for a question |
|---|---|
| 10 | 0.03 seconds |
| 50 | 0.13 seconds |
| 200 | 0.5 seconds |
| all 57,986 | about 2.5 minutes |

Often from 30 to 100 are taken. The more there are, the more seldom the right document is lost, but the longer the wait. In the 2019 article that started such networks a thousand passages were reranked.

## When it doesn’t help

**The right document wasn’t found in the first step.** Reranking can’t add it. So look first at how often it is among the fifty, and only then at the order.

**The first step is already good.** In the lesson reranking raised the result of a search by meaning from 42 to 54%. Then the network was trained further on such papers and a search by words was added. Together they gave 56% without reranking, and reranking changed nothing there.

**The model was taught on something else.** Then its order may be worse than the first one. In the lesson the best result, 59%, came when the places of a document before and after reranking were joined into one score.
