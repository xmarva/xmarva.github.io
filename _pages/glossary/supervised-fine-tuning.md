---
layout: term
permalink: /glossary/supervised-fine-tuning/
term: supervised-fine-tuning
title: "Supervised fine-tuning"
aka: "SFT, instruction tuning"
seo_title: "Supervised fine-tuning, how a model learns to answer"
seo_description: "Supervised fine-tuning shows a language model good answers until it answers like an assistant. What the examples look like, with GPT-2 in Python."
answer: "Supervised fine-tuning is the stage at which a language model is taught to answer people. Before it the model has read a huge number of texts and can continue any of them, but it doesn’t know that a question should be followed by an answer. So it is shown questions with good answers written for it, and it learns to continue a question in the same way. After this stage a model that continues texts becomes an assistant."
draw:
  label: "What GPT-2 writes after two questions before and after training on twelve examples."
  cells:
    - { name: "before", cells: ["-The capital of Germany is the capital…"] }
    - { name: "after", cells: ["+Berlin."] }
    - { name: "before", cells: ["-They drink milk. Answer: They drink…"] }
    - { name: "after", cells: ["+Water."] }
  note: "How the small language model GPT-2 continued the questions <em>What is the capital of Germany?</em> and <em>What do cows drink?</em> before and after a short training on twelve other questions with answers."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "How a model that completes documents becomes an assistant, and what comes after that"
sources:
  - "Ouyang, L., Wu, J., Jiang, X., et al. (2022). [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155). NeurIPS."
  - "Zhou, C., Liu, P., Xu, P., et al. (2023). [LIMA: less is more for alignment](https://arxiv.org/abs/2305.11206). NeurIPS."
near: [pretraining, rlhf, dpo, fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-supervised-fine-tuning.png
og_image_alt: "Supervised fine-tuning, how a model learns to answer"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Twelve examples

GPT-2 is a small language model of 2019, trained only to continue texts. Let us give it twelve short questions with answers, go through them five times and see how its behaviour changes. We test it on two questions that weren’t among the twelve. Each question is written after the word *Question:*, and the model continues after the word *Answer:*.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

pairs = """What is the capital of Italy?|Rome.
What do bees make?|Honey.
How many days are in a week?|Seven.
What colour is grass?|Green.
Who wrote Hamlet?|William Shakespeare.
What is frozen water called?|Ice.
What is the capital of Spain?|Madrid.
Which animal says meow?|A cat.
How many legs does a spider have?|Eight.
What do we breathe?|Air.
What is the capital of Egypt?|Cairo.
Which planet do we live on?|Earth.""".split("\n")

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

def answer(question):
    ids = tokenizer(f"Question: {question}\nAnswer:", return_tensors="pt").input_ids
    out = model.generate(ids, max_new_tokens=16, do_sample=False, pad_token_id=50256)
    return repr(tokenizer.decode(out[0, ids.shape[1]:]))

questions = ["What is the capital of Germany?", "What do cows drink?"]
print("before", *map(answer, questions), sep="\n  ")

optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5)
for epoch in range(5):
    for pair in pairs:
        question, reply = pair.split("|")
        start = tokenizer(f"Question: {question}\nAnswer:").input_ids
        end = tokenizer(f" {reply}<|endoftext|>").input_ids
        ids = torch.tensor([start + end])
        # -100 means that an error in this token isn't counted
        labels = torch.tensor([[-100] * len(start) + end])
        model(ids, labels=labels).loss.backward()
        optimizer.step()
        optimizer.zero_grad()
print("after", *map(answer, questions), sep="\n  ")
```

<pre class="gl-out gl-told" markdown="0"><code>before
  ' The capital of Germany is the capital of the German people.\nThe capital of'
  ' They drink milk.\nAnswer: They drink milk.\nAnswer: They drink'
after
  ' Berlin.&lt;|endoftext|&gt;'
  ' Water.&lt;|endoftext|&gt;'</code></pre>

Before the training GPT-2 repeats itself. It says that the capital of Germany is the capital of the German people, and about cows it repeats the same line. The sign `\n` in the output means a new line.

After it, the model gives a short answer and stops. The mark `<|endoftext|>` means “the end”, and the model puts it there itself, because every example ended with it.

Among the twelve questions there was nothing about Germany or cows. The model had met Berlin before, in the texts it had read. The examples taught it how to answer, briefly and to the point.

This is a small model, and it makes many mistakes on other questions. For large models the principle is the same.

## What is computed

At this stage the model learns as it did before. It predicts every next [token](/glossary/token/), that is, a word or a piece of a word, and its numbers are corrected according to the error.

There is one difference. The error is counted only in the answer. The model doesn’t have to be able to write questions, so the question’s tokens are marked with the number −100, and PyTorch, the library in which the program is written, skips them.

$$L = -\frac{1}{n} \sum_{t \in A} \ln p_t$$

Here $$L$$ is the error, $$A$$ is the tokens of the answer, $$n$$ is how many there are, and $$p_t$$ is the probability the model gave to the right token at place $$t$$. The sign $$\sum$$ means that the logarithms are added up over all these tokens. This is [cross-entropy](/glossary/cross-entropy/), the usual measure of error.

## How many examples are needed

For InstructGPT, from which ChatGPT grew, OpenAI hired about 40 people who wrote good answers to requests and compared answers. At this stage about 13 thousand requests with answers were used.

In 2023 the authors of LIMA took a model with 65 billion numbers and showed it only 1,000 examples, but carefully chosen ones. The answers turned out well, and the authors concluded that nearly all of a model’s knowledge comes from the first stage, [pretraining](/glossary/pretraining/).

That is why the examples are chosen with care. If there are mistakes or empty phrases in the examples, the model will learn those too.

## What it can’t do

This method shows the model only good answers. It doesn’t learn which of two acceptable answers is better, or what to avoid. So the next stage is usually training on people’s preferences, where people compare two answers and choose one. This is how [RLHF](/glossary/rlhf/) works.

The method is a kind of [fine-tuning](/glossary/fine-tuning/), that is, extra training of a finished model. The word *supervised* means that there is a ready right answer for each question.
