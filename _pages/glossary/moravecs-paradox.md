---
layout: term
permalink: /glossary/moravecs-paradox/
term: moravecs-paradox
title: "Moravec’s paradox"
aka: "Moravec paradox"
seo_title: "Moravec’s paradox, why the easy is hard for AI"
seo_description: "Moravec’s paradox says that chess and exams are easier for machines than walking, seeing or folding a towel. Why it is so, and a check with a small program."
answer: "Moravec’s paradox is the observation that what is hard for people is often easy for a machine, and the other way round. A computer has long beaten the champions at chess and does sums in an instant, but a robot still finds it hard to clear a table that a five-year-old would clear without a thought. The roboticist Hans Moravec described this in 1988. He explained it by evolution. Sight and movement have been improving for hundreds of millions of years, and we don’t notice how much work they take."
draw:
  label: "How often a small neural network recognises a handwritten digit. In place 93 percent, moved by one dot 55, by two dots 16."
  rows:
    - { name: "digit in place", width: 93, text: "93%", rest: true }
    - { name: "1 dot away", width: 55, text: "55%" }
    - { name: "2 dots away", width: 16, text: "16%" }
  note: "How often a small neural network recognises a handwritten digit if it is moved aside by one or two dots. The whole picture is eight dots wide. Such a shift would hardly trouble a person."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "What robots and video models can do, and what a baby knows about falling objects"
sources:
  - "Moravec, H. (1988). Mind children: the future of robot and human intelligence. Harvard University Press."
  - "Assran, M., Bardes, A., Fan, D., et al. (2025). [V-JEPA 2: self-supervised video models enable understanding, prediction and planning](https://arxiv.org/abs/2506.09985)."
near: [visual-search, marrs-levels, ventral-stream, physical-symbol-system]
og_image: https://modelsofmind.com/assets/img/glossary/card-moravecs-paradox.png
og_image_alt: "Moravec’s paradox, why the easy is hard for AI"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What Moravec noticed

By the 1980s programs proved theorems, solved problems from intelligence tests and played decent draughts and chess. Yet a robot cart that Moravec himself worked on took about five hours to cross a room with chairs in 1979. Moravec wrote that it is comparatively easy to make a computer play draughts at the level of an adult, and hard or impossible to give it the skills of a one-year-old in perception and movement.

## A check on two tasks

Let one program do something “clever”, play noughts and crosses. It can look through all the positions of the game and never lose. The other task is something any schoolchild does without effort, recognising a handwritten digit, even if it is written a little to the side.

```python
from functools import lru_cache
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier

lines = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
@lru_cache(None)
def best(board, player):                                  # noughts and crosses, looked through to the end
    if any(board[a] == board[b] == board[c] != "." for a, b, c in lines):
        return -1                                         # the previous player has just won
    moves = [i for i in range(9) if board[i] == "."]
    if not moves:
        return 0
    other = "O" if player == "X" else "X"
    return max(-best(board[:i] + player + board[i + 1:], other) for i in moves)

print("noughts and crosses, perfect play:", {1: "win", 0: "draw", -1: "loss"}[best("." * 9, "X")])
print("positions looked through:", best.cache_info().currsize)

x, y = load_digits(return_X_y=True); x = x.reshape(-1, 8, 8) / 16
net = MLPClassifier((100,), max_iter=300, random_state=0).fit(x[:1200].reshape(1200, 64), y[:1200])
for shift in (0, 1, 2):                                   # move the picture of the digit to the right by some dots
    moved = np.roll(x[1200:], shift, axis=2)
    moved[:, :, :shift] = 0
    print(f"digit moved by {shift} dots  recognised {net.score(moved.reshape(-1, 64), y[1200:]):.0%}")
```

<pre class="gl-out" markdown="0"><code>noughts and crosses, perfect play: draw
positions looked through: 5478
digit moved by 0 dots  recognised 93%
digit moved by 1 dots  recognised 55%
digit moved by 2 dots  recognised 16%</code></pre>

The game has been solved completely, there are only 5,478 positions, and with perfect play it is always a draw. With the digits it is different. A small network has learned from 1,200 examples and recognises new ones in 93% of cases. When we move the picture by one dot, 55% are left, and by two dots 16%, while naming a digit at random would give 10%.

Bigger networks have learned to cope with a shift, but it took a special structure and a great many examples.

## Why it is so

**Evolution.** Seeing and moving have been tested by survival for hundreds of millions of years. Abstract thinking, by Moravec’s guess, is less than a hundred thousand years old. It seems hard to us because we haven’t yet got used to it.

**We don’t see our own work.** In monkeys about half of the cortex, the outer layer of the brain, is busy with vision. A person says “I just look and see”, and can’t explain how.

**The world isn’t written down in rules.** In chess there are 64 squares and exact moves. A towel can lie in an endless number of ways.

## Is it still true

Partly. Networks have learned to recognise pictures and speech, which worked badly in 1988. But hands are still behind. In 2025 a model called V-JEPA 2 planned the movements of a robot arm and managed to pick up a cup in 65% of attempts and a box in 25%, thinking for 16 seconds before each move. Meanwhile language models solve problems from mathematics competitions.

One of the reasons is data. There are trillions of words on the internet, and hardly any records of what fingers feel when they tie shoelaces.

## What follows from it

- That a task is difficult for a person tells little about how difficult it will be for a machine. This has to be checked on the task itself.
- Success in an exam doesn’t promise that a model can cope with simple practical things.
- Work with the hands in a changing place, such as that of a nurse, a plumber or a cook, turned out to be harder to automate than many kinds of work with papers.
