---
layout: term
permalink: /glossary/self-consistency/
term: self-consistency
title: "Self-consistency"
aka: "Majority vote, self-consistency decoding"
seo_title: "Self-consistency, how a vote makes a model more accurate"
seo_description: "Self-consistency solves one problem many times and keeps the most frequent answer. When a vote helps, when it does harm, with a simulation in Python."
answer: "Self-consistency is a way of getting a more reliable answer from a language model. The same problem is solved many times, each time a little differently, and the answer that comes up most often is kept. It works because there is usually one right answer, while mistakes come out different and rarely agree. The model itself stays the same, only more computation is spent on the question."
draw:
  label: "How often the vote gives the right answer if one attempt is right in 40% of cases and the mistakes are scattered. 1 attempt 39%, 5 attempts 58%, 20 attempts 89%, 40 attempts 98%."
  rows:
    - { name: "1 attempt", width: 39, text: "39%", rest: true }
    - { name: "5 attempts", width: 58, text: "58%" }
    - { name: "20 attempts", width: 89, text: "89%" }
    - { name: "40 attempts", width: 98, text: "98%" }
  note: "How often a vote gives the right answer when a single attempt is right in 40% of cases and the mistakes are spread over five different answers. This is a simulation, 5,000 votes for each number of attempts."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "A puzzle in which a vote of 100 attempts gave only 9%, and what helped more"
sources:
  - "Wang, X., Wei, J., Schuurmans, D., et al. (2022). [Self-consistency improves chain of thought reasoning in language models](https://arxiv.org/abs/2203.11171). ICLR 2023."
near: [test-time-compute, chain-of-thought, softmax, reward-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-self-consistency.png
og_image_alt: "Self-consistency, how a vote makes a model more accurate"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Where different solutions come from

A language model chooses each next word at random, and the likelier words are chosen more often. How strongly chance interferes is set by the [temperature](/glossary/softmax/). At zero the model always takes the likeliest word, and all the attempts come out the same. For a vote the temperature is set above zero, and then the solutions differ.

Suppose a problem was solved five times and the answers were 54, 54, 48, 54, 114. The vote gives 54. The reasoning in the attempts may differ, and only the final answers are counted.

## When a vote helps and when it does harm

Let us check on a simulation how the number of attempts matters. We don’t need a language model for it. One attempt gives the right answer, 42, in 40% of cases.

In the first variant the mistakes are scattered, and each of the five wrong answers comes up in 12% of cases. In the second there is a common mistake, the answer 24, and it comes up in 50% of cases, more often than the right one.

```python
import random
from collections import Counter

random.seed(0)

def solve(chances):  # one attempt, 42 is the right answer
    return random.choices(list(chances), weights=chances.values())[0]

def vote(chances, attempts):
    answers = Counter(solve(chances) for _ in range(attempts))
    return answers.most_common(1)[0][0]

scattered = {42: 40, 41: 12, 43: 12, 24: 12, 84: 12, 36: 12}   # different mistakes
trap = {42: 40, 24: 50, 41: 5, 43: 5}                          # one common mistake

print("forty attempts", Counter(solve(scattered) for _ in range(40)).most_common())
print("attempts               1    5   20   40")
for name, chances in (("scattered mistakes", scattered), ("a common mistake", trap)):
    shares = [sum(vote(chances, n) == 42 for _ in range(5000)) / 5000 for n in (1, 5, 20, 40)]
    print(f"{name:19}", " ".join(f"{share:4.0%}" for share in shares))
```

<pre class="gl-out" markdown="0"><code>forty attempts [(42, 9), (41, 8), (36, 7), (84, 6), (24, 6), (43, 4)]
attempts               1    5   20   40
scattered mistakes   39%  58%  89%  98%
a common mistake     40%  40%  32%  25%</code></pre>

The first line shows the answers of forty attempts, *(42, 9)* means that 42 came up nine times. The answer 42 has won, though only nine attempts of forty gave it. On average there would be sixteen, this time chance was against it, and nine were enough.

The lower lines show the shares of right votes for 1, 5, 20 and 40 attempts. If the mistakes are scattered, 40 attempts turn 39% into 98%. One attempt gave 39%, slightly less than 40, because every attempt is a matter of chance. The right answer doesn’t need to have more than half of the votes, it only has to be the most frequent.

If there is a common mistake, the vote does harm. With one attempt the answer is right in 40% of cases, and with 40 attempts in 25%. A vote strengthens what the model is inclined to, and if it is inclined to a mistake, it strengthens the mistake.

## What it gives on real models

Xuezhi Wang and colleagues at Google proposed the method in 2022. PaLM, a language model with 540 billion weights, solved 56.5% of the problems from a set for schools when it wrote one solution step by step. With a vote of 40 solutions it was 74.4%.

Such reasoning is called a [chain of thought](/glossary/chain-of-thought/), and a vote is usually used together with it.

## What it costs

Forty attempts cost forty times more than one. They can be run at the same time, so the wait hardly grows.

The gain falls with the number of attempts. In our simulation the first four additional attempts added 19 percentage points, and the last twenty only 9.

The vote needs answers that can be compared, such as a number, a word or a choice from a list. For a letter or a story it doesn’t work, because no two of them are the same. If an answer can be checked, for example by running a program, a check is better than a vote. This is compared on the page about [test-time compute](/glossary/test-time-compute/).
