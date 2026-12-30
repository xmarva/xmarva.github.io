---
layout: term
permalink: /glossary/context-engineering/
term: context-engineering
title: "Context engineering"
aka: "Prompt engineering, context management"
seo_title: "Context engineering, what a model should see now"
seo_description: "Context engineering decides what to put into a request to a language model and what to leave out. Why extra facts lead to mistakes, with a measurement on GPT-2."
answer: "Context engineering is the choice of what a language model sees in each request. The model has no other memory of your task. Everything it knows about it is in the context, the text it was given, that is, the instructions, the documents, the earlier messages and the results of programs. If something needed is missing, the model may make it up, and if there is too much, it may get confused. So only what is needed for this step is chosen for each step."
draw:
  label: "Share of right answers of GPT-2 about one person’s city. 95% when only this person is in the context, 50% with one more, 32% with three more, 16% with seven more."
  rows:
    - { name: "needed line", width: 95, text: "95%" }
    - { name: "+ 1 other", width: 50, text: "50%", rest: true }
    - { name: "+ 3 others", width: 32, text: "32%", rest: true }
    - { name: "+ 7 others", width: 16, text: "16%", rest: true }
  note: "How often the small language model GPT-2 named the right city of a person when the context held facts about this person alone and about other people too. Large models get confused later and less."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "How tools were added to language models, and their results to the context"
sources:
  - "Liu, N. F., Lin, K., Hewitt, J., et al. (2023). [Lost in the middle: how language models use long contexts](https://arxiv.org/abs/2307.03172). TACL."
near: [context-window, ai-agent, agent-harness, prompt-caching]
og_image: https://modelsofmind.com/assets/img/glossary/card-context-engineering.png
og_image_alt: "Context engineering, what a model should see now"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Why more isn’t better

It seems that the more a model knows, the better it answers. Let us check this on GPT-2, a small language model from 2019.

We give it lines like *Anna lives in Paris.* and ask where Anna lives. The needed line is always there. We only add lines about other people. There are ten cities to choose from, so a random answer would be right in 10% of cases.

```python
import random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()
names = ["Anna", "Peter", "Maria", "Paul", "Laura", "Mark", "Julia", "Simon", "Alice", "Martin", "Sarah", "Daniel",
         "Emma", "Frank", "Helen", "George", "Linda", "Oscar", "Nina", "Victor", "Clara", "Henry", "Diana", "Philip"]
cities = [" London", " Paris", " Berlin", " Madrid", " Rome", " Vienna", " Moscow", " Tokyo", " Boston", " Chicago"]
city_ids = [tokenizer.encode(c)[0] for c in cities]

def right_answers(others, tries=200):
    random.seed(0)
    right = 0
    for _ in range(tries):
        people = random.sample(names, others + 1)
        homes = [random.randrange(len(cities)) for _ in people]
        lines = [f"{p} lives in{cities[h]}." for p, h in zip(people, homes)]
        random.shuffle(lines)
        prompt = " ".join(lines) + f" So the city where {people[0]} lives is"
        ids = tokenizer(prompt, return_tensors="pt").input_ids
        with torch.no_grad():
            scores = model(ids).logits[0, -1, city_ids]
        right += int(scores.argmax()) == homes[0]
    return right / tries

for others in (0, 1, 3, 7, 15, 23):
    print(f"{others:2} other people in the context   right answers {right_answers(others):4.0%}")
```

<pre class="gl-out" markdown="0"><code> 0 other people in the context   right answers  95%
 1 other people in the context   right answers  50%
 3 other people in the context   right answers  32%
 7 other people in the context   right answers  16%
15 other people in the context   right answers  16%
23 other people in the context   right answers  14%</code></pre>

When there was only the needed line, the model was right in 95% of cases. One extra line lowered this to 50%, about what a random choice between the two cities named would give. With seven it was 16%. The model almost always named a city from the context but couldn’t tell whose it was. It was the likeness that got in the way. When we added seven lines about rain, soup and trains in place of other people, 90% of the answers were still right.

GPT-2 is very weak, and today’s models would most likely solve this task without a mistake. But long texts got in the way of much stronger models too. In 2023 Nelson Liu and colleagues showed that models find a fact worse when it is in the middle of a long context than when it is at the beginning or at the end.

## What goes into a context

| Part | What to do with it |
|---|---|
| Instructions | keep them short and put them at the beginning |
| Examples | two or three different ones are usually enough |
| Documents | only the passages that suit the question |
| Results of programs | keep what is important, throw away the rest |
| The earlier conversation | replace the old part with a summary |

A phrase for one request used to be polished by hand, and this was called prompt engineering. An [agent](/glossary/ai-agent/) sends dozens of requests in a row, and each time its context is put together by a program. So people now think about the rules by which it is put together.

## Four techniques

**Fetch in time.** Don’t put all the documents in beforehand. Give the model a list of files and a tool for reading them, and let it open what it needs.

**Compress.** When the conversation has become long, ask the model to write down what has been decided and what remains, and go on from this summary.

**Write down outside.** A plan and notes are kept in a file. The model reads them again when needed, and they don’t take up space all the time.

**Divide.** A separate part of the work, for example reading twenty articles, is given to another model with a clean context, and it returns only a conclusion.

## How to check yourself

Before blaming the model, read the whole text it received. Imagine that this text was given to a person who knows nothing about your task. If this person had to ask something, the model lacks the same thing. If they would get lost among the details, the model probably will too.

An unchanging beginning also saves money. If the instructions stand first and don’t change, the service reads them once for many requests, and this is called [prompt caching](/glossary/prompt-caching/).
