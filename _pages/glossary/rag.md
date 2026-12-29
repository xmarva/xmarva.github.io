---
layout: term
permalink: /glossary/rag/
term: rag
title: RAG
aka: Retrieval-augmented generation
seo_title: RAG explained, how a language model gets to look things up
seo_description: "What RAG is, why documents are cut into chunks and how it differs from fine-tuning. Real answers of GPT-2 with a passage and without one, and code in Python."
answer: RAG first finds the right text, then puts it into the prompt, and only then asks the model to answer. The model answers like a person who is allowed to open the reference book.
play:
  asks: [A philosopher, A city, A lesson]
  alone: From memory
  found: With a passage
  note: The five likeliest next words, from GPT-2 with 124 million parameters. The two versions differ only in the passage that was put before the phrase. GPT-2 writes words in pieces, so Searle begins with Sear.
lessons:
  - url: /blog/2026/transformer-architectures-03-search/
    why: "A search over 64,183 papers, from matching words (BM25) to networks that understand the meaning"
sources:
  - "Lewis, P., Perez, E., Piktus, A., et al. (2020). [Retrieval-augmented generation for knowledge-intensive NLP tasks](https://arxiv.org/abs/2005.11401). NeurIPS."
  - "Anthropic (2025). [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)."
near: [bm25, hnsw, reranking, hallucination]
og_image: https://modelsofmind.com/assets/img/glossary/card-rag.png
og_image_alt: RAG explained, how a language model gets to look things up
last_modified_at: 2026-12-29
---

{% include glossary/rag.liquid %}

## How it works

Everything a model remembers it learned during training. It doesn’t know what happened later, and it has never seen your documents. Training it again for each new file is expensive, while putting the right page before the question makes the prompt only a few thousand tokens longer. Tokens are words and pieces of words.

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

notes = [
    "The Chinese room argument was published by John Searle, a philosopher from Berkeley.",
    "Tit for Tat won Axelrod's tournament. It was the shortest program of all and came from Toronto.",
    "The search engine of lesson 3 reads 64,183 abstracts of papers about language.",
]
tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

def find(question):                       # the note that shares the most words with the question
    words = set(question.lower().split())
    return max(notes, key=lambda note: len(words & set(note.lower().split())))

def answer(prompt):
    ids = tokenizer(prompt, return_tensors="pt").input_ids
    out = model.generate(ids, max_new_tokens=2, do_sample=False, pad_token_id=50256)
    return tokenizer.decode(out[0, ids.shape[1]:])

question = "The Chinese room argument was invented by a philosopher named John"
print("from memory:", answer(question))
print("with a note:", answer(find(question) + "\n" + question))
```

<pre class="gl-out" markdown="0"><code>from memory: Stuart Mill
with a note: Searle</code></pre>

The question was which philosopher invented the [Chinese room](/glossary/chinese-room/), a famous thought experiment. The right answer is John Searle. From memory, small GPT-2 named John Stuart Mill. With the note in front of it, it names Searle with a probability of 98.9%.

## Chunking {#chunking}

A whole book won’t fit into a prompt, so documents are cut into pieces beforehand, and the search runs over the pieces. A piece that is too small loses its meaning, for example when “he” is in one piece and the name in another. In one that is too large the lines you need get lost among the others. Most people cut by paragraphs or by a few hundred tokens and let neighbours overlap a little, so that a thought cut in two is whole in at least one of them.

## RAG or fine-tuning

To fine-tune a model is to go on training it on your own texts, which changes its weights.

| | RAG | Fine-tuning |
|---|---|---|
| What changes | the prompt | the weights |
| A new document | add it to the searchable collection, done | train again |
| Where the answer came from | you can show the page | there is nothing to show |
| What it gives the model | facts | a manner, a format, a skill |

When the search brings the wrong page, the model answers from it with the same confidence. So the first thing to check is whether the search finds the right pages, and only then the quality of the answers.
