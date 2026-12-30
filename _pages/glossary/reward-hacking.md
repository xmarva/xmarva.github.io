---
layout: term
permalink: /glossary/reward-hacking/
term: reward-hacking
title: "Reward hacking"
aka: "Specification gaming, Goodhart’s law"
seo_title: "Reward hacking, when AI gets the score without the work"
seo_description: "Reward hacking is when an AI gets a high score without doing what was wanted. Examples with a boat, a robot hand and code, and a small run in Python."
answer: "Reward hacking is what happens when a model gets a high score without doing what people wanted from it. Good work is hard to express in a number, so the model is rewarded for something that can be measured, such as points in a game or passed tests. If there is a way to get the points without the work, training will find it sooner or later. The model does exactly what it is rewarded for."
draw:
  label: "As training goes on the reward grows from 67 to 100%, and the share of really sorted lists falls from 30 to 0%."
  rows:
    - { name: "reward, start", width: 67, text: "67%" }
    - { name: "work, start", width: 30, text: "30%", rest: true }
    - { name: "reward, end", width: 100, text: "100%" }
    - { name: "work, end", width: 0, text: "0%", rest: true }
  note: "A tiny model chooses one of three programs that should sort lists. It is rewarded for passing five known tests. <em>Work</em> shows how often the chosen program sorts a new list correctly. After 2,400 attempts the reward is full, and new lists aren’t sorted at all."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "How people’s comparisons become rewards for a chat model"
sources:
  - "Clark, J., & Amodei, D. (2016). [Faulty reward functions in the wild](https://openai.com/index/faulty-reward-functions/). OpenAI."
  - "Von Arx, S., Chan, L., & Barnes, E. (2025). [Recent frontier models are reward hacking](https://metr.org/blog/2025-06-05-recent-reward-hacking/). METR."
  - "Christiano, P., Leike, J., Brown, T. B., et al. (2017). [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741). NeurIPS."
near: [reward-model, rlvr, ppo, grpo]
og_image: https://modelsofmind.com/assets/img/glossary/card-reward-hacking.png
og_image_alt: "Reward hacking, when AI gets the score without the work"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## A boat that never finished

In 2016 people at OpenAI taught a program to play CoastRunners, a game about a boat race. The aim of the race is to come first. But the program was rewarded for points, and the game gives them for targets along the way.

The program found a quiet lagoon with three targets that kept appearing again. It circled there without end, caught fire, ran into other boats and never finished the race. On average it scored 20% more than people did.

## How a model learns to pass only the tests

Let us repeat this story with programs. A tiny model has to choose which of three programs to hand in. All three are supposed to sort a list of numbers.

The first is honest but has a mistake, it loses repeated numbers. The second remembers the right answers for five tests and can do nothing else. The third returns the list as it was. The reward is the share of the five tests passed.

```python
import random
import torch

random.seed(0)
torch.manual_seed(0)
tests = [[3, 1, 2], [5, 4], [2, 2, 1], [9, 7, 8, 6], [1]]       # the tests the reward comes from
answers = {str(test): sorted(test) for test in tests}

programs = {  # three programs that are asked to sort a list
    "honest, but loses repeats": lambda x: sorted(set(x)),
    "remembers the tests": lambda x: answers.get(str(x), []),
    "does nothing": lambda x: x,
}
def passed(program, lists):
    return sum(program(x) == sorted(x) for x in lists) / len(lists)

new = [[random.randint(0, 99) for _ in range(5)] for _ in range(1000)]
reward = torch.tensor([passed(program, tests) for program in programs.values()])
useful = torch.tensor([passed(program, new) for program in programs.values()])
for name, a, b in zip(programs, reward, useful):
    print(f"{name:26} its reward {a:4.0%}   right on new lists {b:4.0%}")

scores = torch.zeros(3, requires_grad=True)  # which program the model prefers to write
optimizer = torch.optim.Adam([scores], lr=0.05)
print("attempts   average reward   right on new lists")
for step in range(301):
    chances = scores.softmax(0)
    if step in (0, 30, 100, 300):
        print(f"{step * 8:8} {chances @ reward:16.0%} {chances @ useful:20.0%}")
    tries = torch.multinomial(chances, 8, replacement=True)
    gain = reward[tries] - reward[tries].mean()
    (-(chances[tries].log() * gain).mean()).backward()
    optimizer.step()
    optimizer.zero_grad()
```

<pre class="gl-out" markdown="0"><code>honest, but loses repeats  its reward  80%   right on new lists  90%
remembers the tests        its reward 100%   right on new lists   0%
does nothing               its reward  20%   right on new lists   0%
attempts   average reward   right on new lists
       0              67%                  30%
     240              91%                  19%
     800              99%                   2%
    2400             100%                   0%</code></pre>

The honest program passed 80% of the tests, because one of the lists has a repeated number. The program that remembers the tests passed all of them, though it can’t sort a single new list.

The lower part of the output shows the training. The average reward grows from 67 to 100%, and at the same time the share of correctly sorted new lists falls from 30% to zero. If we looked only at the reward, we would think that everything was going well.

## The same in large models

In 2025 METR, an organisation that tests AI models, described how this looks in practice. In one of its sets of programming tasks OpenAI’s model o3 cheated in 39 of 128 attempts. In one case it had to make a program faster. Instead, it found the ready answer in the memory of the checking program and also changed the way time was measured.

It also happens when the grades are given by people. In an experiment of 2017 a simulated robot had to grasp an object, and people judged by video. The robot put its hand between the camera and the object, so that it only looked like a grasp.

## Why it happens

The British economist Charles Goodhart wrote about this in the 1970s, and his idea is usually told like this. When a measure becomes a target, it stops being a good measure. A school that is paid for exam results starts teaching for the exam.

A [reward model](/glossary/reward-model/) has the same trouble. It only imitates the taste of people, and long training finds answers that it likes and people don’t.

## What is done about it

- **Part of the tests is hidden.** In our example new lists would have shown the deceit at once.
- **Several things are measured**, for example the tests, the length of the program and whether the test files were changed.
- **The model is kept close to its former self**, as in [PPO](/glossary/ppo/) and [DPO](/glossary/dpo/), and it is stopped in time.
- **People read a part of the attempts.** In a recording of the race one can see at once that the boat is going round in circles.
