---
layout: term
permalink: /glossary/fine-tuning/
term: fine-tuning
title: "Fine-tuning"
aka: "Finetuning, transfer learning"
seo_title: "Fine-tuning, teaching a finished model a new task"
seo_description: "What fine-tuning of a model is, how it differs from training from scratch, what the model forgets, and when a good prompt is enough. With GPT-2 in Python."
answer: "Fine-tuning means training a finished model, for example a language model, a little more on your own examples. The model has already read a huge number of texts and knows the language, so a new task takes it hundreds or thousands of examples where training from nothing would take billions of words. In this way a general model is turned into one that sorts emails, writes in a certain style or knows the terms of some field."
draw:
  label: "Error on Python’s manual after the same short training. GPT-2 that had read many texts went from 2.68 to 1.89, an empty GPT-2 from 10.57 to 5.13."
  rows:
    - { name: "finished, before", width: 25, text: "2.68", rest: true }
    - { name: "finished, after", width: 18, text: "1.89" }
    - { name: "empty, before", width: 100, text: "10.57", rest: true }
    - { name: "empty, after", width: 49, text: "5.13" }
  note: "The error of two models on Python’s manual before and after the same short training. The finished one had read many texts before, and the empty one started from random numbers. The smaller the error, the better the model predicts the next word."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "Fine-tuning a model to find personal data in documents, step by step"
  - url: /blog/2025/adapters/
    why: "Ways to fine-tune a model without changing all of it"
sources:
  - "McCloskey, M., & Cohen, N. J. (1989). [Catastrophic interference in connectionist networks: the sequential learning problem](https://doi.org/10.1016/S0079-7421%2808%2960536-8). Psychology of Learning and Motivation, 24, 109–165."
  - "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2018). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). NAACL 2019."
near: [supervised-fine-tuning, lora, adapter, pretraining]
og_image: https://modelsofmind.com/assets/img/glossary/card-fine-tuning.png
og_image_alt: "Fine-tuning, teaching a finished model a new task"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Finished and empty

Let us check how much the earlier training is worth. We take two models of the same design. The first is GPT-2, a small language model that OpenAI trained on 40 GB of texts from the web. The second has the same design, but its weights, the numbers a model learns in training, are random, as if it had just been made. Both are given the same 240 pieces of Python’s manual, the documentation of a programming language.

```python
import torch
from pydoc_data.topics import topics  # the manual that comes with Python
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
manual = tokenizer("\n".join(topics.values()), return_tensors="pt").input_ids[0]
new = manual[-4096:].view(16, 256)    # the end of the manual is for the test
manual = manual[:-4096]
story = tokenizer("The harbour was quiet that morning. Three boats had gone out "
                  "before dawn, and nobody expected them back until evening. An old "
                  "man sat on the wall and mended a net.", return_tensors="pt").input_ids

def error(model, ids):
    with torch.no_grad():
        return model(ids, labels=ids).loss.item()

def train(model, steps=60, rate=5e-5):
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    for step in range(steps):
        starts = torch.randint(0, len(manual) - 128, (4,))
        part = torch.stack([manual[s:s + 128] for s in starts])
        model(part, labels=part).loss.backward()
        optimizer.step()
        optimizer.zero_grad()

for name in ("finished GPT-2", "empty GPT-2"):
    torch.manual_seed(0)
    if name.startswith("finished"):
        model = AutoModelForCausalLM.from_pretrained("gpt2")
    else:
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained("gpt2"))
    model.eval()
    before = error(model, new), error(model, story)
    train(model)
    print(f"{name:14} the manual {before[0]:5.2f} -> {error(model, new):.2f}",
          f"  a story {before[1]:5.2f} -> {error(model, story):.2f}")
```

<pre class="gl-out" markdown="0"><code>finished GPT-2 the manual  2.68 -&gt; 1.89   a story  3.81 -&gt; 4.13
empty GPT-2    the manual 10.57 -&gt; 5.13   a story 10.86 -&gt; 9.24</code></pre>

In each line there is the error on two texts, before training on the left of the arrow and after it on the right. The error shows how badly the model predicts the next word or piece of a word. *The manual* is the end of the manual, which isn’t among our 240 pieces. *A story* is a few sentences about boats that have nothing to do with programming.

After the training the finished model has an error of 1.89 on the manual, and the empty one 5.13. It hasn’t even reached the point from which the first one started.

## What is lost

Look at the story. The error of the finished GPT-2 has grown from 3.81 to 4.13. While the model was getting used to the manual, it became a little worse at ordinary stories.

The loss is small here, but it can be much larger. When a model loses its old skills because of new training, people speak of catastrophic forgetting. Michael McCloskey and Neal Cohen described it in 1989 in small networks that learned addition. When such a network was taught to add twos, it forgot how to add ones. So after fine-tuning it is useful to test a model on its old tasks too.

## How it is done

The model is trained in the usual way, but with two differences.

The steps are smaller. The [learning rate](/glossary/learning-rate/), the number that says how strongly the model changes after each portion of examples, is taken several times lower than in the first training, so as not to spoil what has been learned.

And the training is shorter. A few passes through the examples are often enough. If there are few examples and many passes, the model learns them by heart, which is called [overfitting](/glossary/overfitting/).

## Which way to choose

| Way | What changes |
|---|---|
| Full fine-tuning | all the weights of the model |
| [LoRA](/glossary/lora/) and [adapters](/glossary/adapter/) | small additions, the model itself stays as it was |
| Only the last layer | the part that gives the answer |

For large models people usually choose small additions, because they need much less memory.

Which examples to take is a separate choice. For a language model to answer questions, it is shown questions with good answers, and this is called [supervised fine-tuning](/glossary/supervised-fine-tuning/). It can be done in any of these ways.

## When it isn’t needed

If the task can be described in words, begin with the request itself. Explain to the model what you want and show two or three examples. It takes minutes.

If the model has to know your documents, which often change, it is better to find the right passage and put it into the request. This is called [RAG](/glossary/rag/).

Fine-tuning helps when there are many examples and the model has to do the same task many times by the same rules, or when you need a small and cheap model in place of a large one.
