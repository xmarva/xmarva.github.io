---
layout: term
permalink: /glossary/rlvr/
term: rlvr
title: "RLVR"
aka: "Reinforcement learning with verifiable rewards"
seo_title: "RLVR, training a model on answers a program can check"
seo_description: "In RLVR a language model solves problems and a program checks the answers and gives the reward. How it works, a small run in Python and where it fails."
answer: "RLVR is a way of training a language model in which a program gives the reward. The model solves a problem, for example in mathematics or programming, and the program checks whether the answer is right. Right attempts are made more likely, wrong ones less likely. People don’t have to grade anything, so there can be millions of attempts. Many models that reason before they answer were trained in this way."
draw:
  label: "How often the model chose the right way of adding fractions after 0, 160, 400 and 1,600 attempts. 25, 67, 92 and 99%."
  rows:
    - { name: "0 attempts", width: 25, text: "25%", rest: true }
    - { name: "160 attempts", width: 67, text: "67%" }
    - { name: "400 attempts", width: 92, text: "92%" }
    - { name: "1,600 attempts", width: 99, text: "99%" }
  note: "How often a tiny model chose the right way of adding fractions out of four. Nobody told it which way was right. It only learned after each attempt whether the answer was correct."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "What a chat model is taught before rewards come in"
sources:
  - "Lambert, N., Morrison, J., Pyatkin, V., et al. (2024). [Tulu 3: pushing frontiers in open language model post-training](https://arxiv.org/abs/2411.15124). arXiv."
  - "DeepSeek-AI. (2025). [DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning](https://arxiv.org/abs/2501.12948). arXiv."
near: [grpo, reasoning-model, reward-hacking, reward-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-rlvr.png
og_image_alt: "RLVR, training a model on answers a program can check"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What a check looks like

The word *verifiable* in the name means that the answer can be checked by a rule. Here are some examples.

| Task | How the program checks it |
|---|---|
| A problem in mathematics | compares the number with the known answer |
| Write a function in Python | runs it on tests |
| Write a query to a database | compares the table it returned with the right one |
| Answer in no more than 50 words | counts the words |

For a poem or a letter of condolence there is no such rule. There people compare the answers, or a [reward model](/glossary/reward-model/) that imitates the choice of people.

## Fractions without a teacher

Let us see how a right method can be learned from a check alone. Our model is very small, it is just four numbers that say how willingly it chooses each of four ways of adding fractions. Three of the ways are wrong. For example, some pupils add tops with tops and bottoms with bottoms, and 1/2 + 1/3 becomes 2/5.

The program gives a random problem, and the model makes eight attempts at it. An attempt with the right answer gets the reward 1, the others get 0. Then the ways that got more than the average become more likely.

```python
import random
from fractions import Fraction
import torch

ways = {  # four ways to add a/b and c/d, and only one of them is right
    "add tops, add bottoms": lambda a, b, c, d: Fraction(a + c, b + d),
    "add tops, multiply bottoms": lambda a, b, c, d: Fraction(a + c, b * d),
    "bring to one bottom": lambda a, b, c, d: Fraction(a * d + c * b, b * d),
    "multiply both": lambda a, b, c, d: Fraction(a * c, b * d),
}
names = list(ways)

def check(answer, a, b, c, d):  # the reward comes from a check, no person is needed
    return 1.0 if answer == Fraction(a, b) + Fraction(c, d) else 0.0

random.seed(0)
torch.manual_seed(0)
scores = torch.zeros(4, requires_grad=True)
optimizer = torch.optim.Adam([scores], lr=0.05)
seen = []
for step in range(201):
    chances = scores.softmax(0)
    if step in (0, 20, 50, 200):
        seen.append(chances.tolist())
    problem = [random.randint(1, 9) for _ in range(4)]
    tries = torch.multinomial(chances, 8, replacement=True)  # eight attempts at one problem
    reward = torch.tensor([check(ways[names[i]](*problem), *problem) for i in tries])
    loss = -(chances[tries].log() * (reward - reward.mean())).mean()
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

print(f"{'attempts made':27}   0  160  400 1600")
for name, row in zip(names, zip(*seen)):
    print(f"{name:26}", " ".join(f"{share:4.0%}" for share in row))
```

<pre class="gl-out" markdown="0"><code>attempts made                 0  160  400 1600
add tops, add bottoms       25%  11%   3%   0%
add tops, multiply bottoms  25%  11%   3%   0%
bring to one bottom         25%  67%  92%  99%
multiply both               25%  11%   2%   0%</code></pre>

At first the model chooses each way in 25% of cases. After 1,600 attempts it brings fractions to one bottom, that is, to a common denominator, in 99% of cases. The rule of addition was never explained to it, it was only told whether the result was right.

## In language models

A language model has no list of four ways. It writes a solution [step by step](/glossary/chain-of-thought/), and every solution is a little different. Those that ended in the right answer are made more likely, and with them the habits that helped, such as checking a result or trying another way.

The name RLVR was given to the method in 2024 by the authors of the open model Tulu 3 from the Allen Institute for AI. They rewarded the model for right answers in mathematics and for following instructions that a program can check.

In 2025 DeepSeek showed how much this can give. Its model R1-Zero solved 15.6% of the problems of AIME, a mathematics competition for school students, at the beginning of such training and 77.9% at the end. The model itself was changed with [GRPO](/glossary/grpo/), a method that compares several attempts at the same problem.

## Where the check fails

The program looks only at the result. In our example, if both bottoms are 1, the wrong way *add tops, multiply bottoms* also gives the right answer and gets a reward. This happens rarely, so it did no harm. But a language model may also come to the right number by wrong reasoning, and nobody will notice.

Weak tests are worse. If a function is checked on three examples, the model may write a function that knows only these three. This is [reward hacking](/glossary/reward-hacking/), and so good checks need a lot of work.
