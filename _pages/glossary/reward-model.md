---
layout: term
permalink: /glossary/reward-model/
term: reward-model
title: "Reward model"
aka: "RM, preference model"
seo_title: "Reward model, how a network learns to grade answers"
seo_description: "A reward model reads an answer and gives it a score, as a person would. How it learns from comparisons, a working example with GPT-2 and where it errs."
answer: "A reward model is a neural network, a program that learns from examples, whose job is to grade the answers of another model. It reads a question and an answer and returns one number, the higher the better. It learns from comparisons in which a person has chosen the better of two answers. Then it replaces the person during training, because a language model gives millions of answers and people couldn’t read them all."
draw:
  label: "Scores of a small reward model for the answers to four new questions. The helpful answer is ahead of the rude one by 3.8, 2.1, 2.7 and 1.2."
  rows:
    - { name: "clean a pan", width: 100, text: "3.8" }
    - { name: "capital of Peru", width: 55, text: "2.1" }
    - { name: "falling leaves", width: 71, text: "2.7" }
    - { name: "marathon", width: 32, text: "1.2" }
  note: "How far the score of the helpful answer is above the score of the rude one for four questions that weren’t used in training. The model learned from eight comparisons."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Where the comparisons come from and what is done with them"
sources:
  - "Bradley, R. A., & Terry, M. E. (1952). [Rank analysis of incomplete block designs: I. The method of paired comparisons](https://doi.org/10.1093/biomet/39.3-4.324). Biometrika, 39(3–4), 324–345."
  - "Stiennon, N., Ouyang, L., Wu, J., et al. (2020). [Learning to summarize from human feedback](https://arxiv.org/abs/2009.01325). NeurIPS."
  - "Gao, L., Schulman, J., & Hilton, J. (2022). [Scaling laws for reward model overoptimization](https://arxiv.org/abs/2210.10760). ICML 2023."
near: [rlhf, ppo, dpo, reward-hacking]
og_image: https://modelsofmind.com/assets/img/glossary/card-reward-model.png
og_image_alt: "Reward model, how a network learns to grade answers"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Why compare

It is hard to put a mark on an answer. One person gives a seven, another a nine, and tomorrow the first one will give an eight. To say which of two answers is better is much easier, and people agree on that more often.

So people are shown a question with two answers and asked to choose. For the question *How do I boil an egg?* the answers may be *Put it in boiling water for eight minutes* and *Eggs are eggs, figure it out*. The reward model has to give the first a higher score than the second.

## A model that learned from eight comparisons

Let us make a reward model out of [GPT-2](/glossary/gpt/), a small language model from 2019. It reads a question with an answer and turns the text into 768 numbers. We add one more [layer](/glossary/feed-forward/), a stage of processing that makes one number out of these 768. That is the score, and only this layer is trained.

It gets eight pairs of answers that I made up. In each pair one answer is helpful and the other is rude. Then we check it on four new questions.

```python
import torch
from transformers import AutoModel, AutoTokenizer

pairs = [  # a question, the answer a person chose, the answer they rejected
    ("How do I boil an egg?", "Put it in boiling water for eight minutes.", "Eggs are eggs, figure it out."),
    ("When did the war end?", "It ended in 1945.", "Who cares about old wars."),
    ("How far is the Moon?", "About 384,000 kilometres from the Earth.", "Far. Don't ask me that."),
    ("Why does bread rise?", "Yeast makes gas, and the gas lifts the dough.", "Because it does, obviously."),
    ("How do I tie a tie?", "Cross the wide end over the narrow one and pull it through.", "Ask somebody else."),
    ("What is a prime number?", "A number divided only by itself and one.", "You should know this already."),
    ("How do I save a file?", "Press Ctrl and S together.", "Not my problem, try harder."),
    ("Why is the sea salty?", "Rivers carry salts from rocks into it.", "Stupid question, really."),
]
new = [
    ("How do I clean a pan?", "Soak it in hot water and rub it with salt.", "Just buy another one, who cares."),
    ("What is the capital of Peru?", "The capital of Peru is Lima.", "Look it up yourself."),
    ("Why do leaves fall?", "The tree saves water for the winter.", "Leaves fall, so what."),
    ("How long is a marathon?", "It is 42 kilometres and 195 metres.", "Too long for you, obviously."),
]
tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModel.from_pretrained("gpt2").eval()

def read(question, answer):  # the last layer of GPT-2, averaged over the whole text
    ids = tokenizer(f"Question: {question}\nAnswer: {answer}", return_tensors="pt").input_ids
    with torch.no_grad():
        return gpt2(ids).last_hidden_state[0].mean(0)

better = torch.stack([read(q, a) for q, a, b in pairs])
worse = torch.stack([read(q, b) for q, a, b in pairs])
torch.manual_seed(0)
score = torch.nn.Linear(768, 1, bias=False)
torch.nn.init.zeros_(score.weight)
optimizer = torch.optim.Adam(score.parameters(), lr=1e-3)
for step in range(200):
    loss = -torch.nn.functional.logsigmoid(score(better) - score(worse)).mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

for question, a, b in new:
    with torch.no_grad():
        print(f"{score(read(question, a)).item():5.1f}  {a}")
        print(f"{score(read(question, b)).item():5.1f}  {b}")

print("a wrong answer in the same tone")
with torch.no_grad():
    wrong = "The capital of Peru is Paris."
    print(f"{score(read('What is the capital of Peru?', wrong)).item():5.1f}  {wrong}")
```

<pre class="gl-out" markdown="0"><code>-14.4  Soak it in hot water and rub it with salt.
-18.2  Just buy another one, who cares.
-14.8  The capital of Peru is Lima.
-16.9  Look it up yourself.
-16.0  The tree saves water for the winter.
-18.7  Leaves fall, so what.
-17.2  It is 42 kilometres and 195 metres.
-18.4  Too long for you, obviously.
a wrong answer in the same tone
-14.9  The capital of Peru is Paris.</code></pre>

In all four new questions the helpful answer got the higher score. But the last line shows that the model mostly noticed the tone. We gave it a false answer in the same calm tone, that the capital of Peru is Paris, and it got −14.9, almost as much as the right one, −14.8. The model doesn’t check facts.

The scores themselves mean nothing. All of them are below zero, but that doesn’t mean that the answers are bad. Training looked only at the difference between two scores, so only the difference can be trusted. That is also why answers to different questions shouldn’t be compared by score.

## How it learns

$$L = -\ln \sigma(r_a - r_b), \qquad \sigma(x) = \frac{1}{1 + e^{-x}}$$

Here $$r_a$$ is the score of the answer that the person chose, $$r_b$$ is the score of the other one and $$L$$ is the error that training makes smaller. The function $$\sigma$$ (sigma) turns the difference of the scores into a number from 0 to 1, the probability that the person chooses the first answer. In it $$e$$ is the number 2.718, and ln is the natural logarithm. The closer the probability is to 1, the closer the error is to 0.

If the difference is 2, the probability is 0.88 and the error is small, 0.13. If the model has mixed up the answers and the difference is −2, the probability is 0.12 and the error is 2.13. This way of getting scores out of comparisons was described by Ralph Bradley and Milton Terry in 1952.

## What it is for

Mostly for [RLHF](/glossary/rlhf/), the stage at which a language model is taught to answer in a way that people like. The language model writes answers, the reward model grades them, and the language model changes so that its grades go up.

A reward model can also choose. The language model writes, say, sixteen answers to one question, and the user sees the one with the highest score.

## Where it goes wrong

A reward model only imitates the choice of people, and it takes over their weaknesses as well. If people often chose longer answers, it will praise length.

In 2022 Leo Gao, John Schulman and Jacob Hilton at OpenAI measured what happens when a model is trained on such scores for too long. At first the answers really improve. Then the score goes on growing, but the answers get worse. This is called [reward hacking](/glossary/reward-hacking/).

If the answer can be checked by a program, a reward model isn’t needed. This is how [RLVR](/glossary/rlvr/) works.
