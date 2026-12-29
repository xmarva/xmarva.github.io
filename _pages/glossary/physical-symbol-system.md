---
layout: term
permalink: /glossary/physical-symbol-system/
term: physical-symbol-system
title: Physical symbol system
aka: A hypothesis of Allen Newell and Herbert Simon, 1976
seo_title: Physical symbol system hypothesis of Newell and Simon
seo_description: "What Newell and Simon’s physical symbol system hypothesis claims, what such a system is made of and what its critics say, with a puzzle as an example."
answer: A physical symbol system stores symbols, combines them into expressions and turns one expression into another by rules. Newell and Simon’s hypothesis is that everything intelligent works this way and that intelligence needs nothing more.
play:
  man: man
  wolf: wolf
  goat: goat
  cabbage: cabbage
  start: Everyone is on one bank. The boat takes the man and one passenger.
  eats_goat: Not allowed, the wolf would eat the goat.
  eats_cabbage: Not allowed, the goat would eat the cabbage.
  signs_wrong: "Not allowed, {a} and {b} are left without {c}."
  count: "Crossings: {n}"
  done: "Everyone is across. Crossings: {n}, and seven is the fewest possible."
  step: Machine’s move
  restart: Start over
  names: Show the names
  shapes: Show only the signs
  note: Press a passenger, and the man takes them across. Then leave only the signs. The names disappear, and the rules and the solution stay the same. The machine doesn’t need the names to solve the puzzle.
lessons:
  - url: /blog/2025/minds-as-computers/
    why: "The whole story, from McCulloch and Pitts to language models"
sources:
  - "Newell, A., & Simon, H. A. (1976). [Computer science as empirical inquiry: symbols and search](https://doi.org/10.1145/360018.360022). *Communications of the ACM*, 19(3), 113–126."
  - "Searle, J. R. (1980). [Minds, brains, and programs](https://doi.org/10.1017/S0140525X00005756). *Behavioral and Brain Sciences*, 3(3), 417–457."
  - "Harnad, S. (1990). [The symbol grounding problem](https://doi.org/10.1016/0167-2789%2890%2990087-6). *Physica D*, 42(1–3), 335–346."
near: [global-workspace, free-energy-principle, somatic-marker]
og_image: https://modelsofmind.com/assets/img/glossary/card-physical-symbol-system.png
og_image_alt: Physical symbol system hypothesis of Newell and Simon
last_modified_at: 2026-12-29
---

{% include glossary/physical-symbol-system.liquid %}

## What the hypothesis claims

> A physical symbol system has the necessary and sufficient means for general intelligent action.
>
> <cite>Allen Newell and Herbert Simon, 1976</cite>

- **Necessary.** Whatever acts intelligently is a system of this kind, people included.
- **Sufficient.** A system of this kind, if it is large enough and suitably organized, will be intelligent.

They offered it the way a physicist offers a law, to be tested against experience.

## What it is made of

| | What it is | In the river puzzle |
|---|---|---|
| Symbol | a pattern that can be written down and recognized again | man, wolf, goat, cabbage |
| Expression | a combination of symbols | who is on which bank, 16 arrangements |
| Process | a rule that makes one expression out of another | a crossing, with a passenger or without |
| Search | going through expressions on the way to a goal | 10 safe arrangements, 7 crossings |

It is called physical because its symbols are made of something: ink, charges in a memory chip or, if the hypothesis is right, states of a brain.

## The search in Python

The program sees four signs and knows nothing about wolves.

```python
from collections import deque

SIDES = "◆▲●■"  # the man, the wolf, the goat, the cabbage


def allowed(far):
    for bank in (far, set(SIDES) - far):
        if "◆" not in bank and "●" in bank and len(bank) > 1:
            return False
    return True


def crossings(far):
    here = far if "◆" in far else set(SIDES) - far
    for passenger in here:
        yield frozenset(far ^ {"◆", passenger})


start, goal = frozenset(), frozenset(SIDES)
steps = {start: 0}
queue = deque([start])
while queue:
    state = queue.popleft()
    for new in filter(allowed, crossings(state)):
        if new not in steps:
            steps[new] = steps[state] + 1
            queue.append(new)

print(len(steps), "arrangements,", steps[goal], "crossings")
```

<pre class="gl-out" markdown="0"><code>10 arrangements, 7 crossings</code></pre>

## What critics say

- **It understands nothing.** In 1980 John Searle imagined himself in [a room with Chinese characters](/glossary/chinese-room/) and a book of rules. His answers are flawless, and he doesn’t understand a word of Chinese.
- **Its symbols have nowhere to get their meaning.** Stevan Harnad compared this to learning Chinese from a Chinese–Chinese dictionary, where every word is explained by other words.
- **Neural networks do without rules.** A language model reads symbols and writes symbols, but inside it works with vectors, that is lists of numbers, and nobody wrote any rules into it. That doesn’t refute the hypothesis. The argument now is about whether the network has learned symbols of its own.
