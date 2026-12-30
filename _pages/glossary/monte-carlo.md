---
layout: term
permalink: /glossary/monte-carlo/
term: monte-carlo
title: "Monte Carlo method"
aka: "Monte Carlo simulation"
seo_title: "Monte Carlo method, answers found by random trials"
seo_description: "The Monte Carlo method replaces a hard calculation with many random trials. Two neighbouring aces in Python, how fast the error falls, and its use in AI."
answer: "The Monte Carlo method finds an answer by trying random cases many times and counting. It is useful when an exact calculation is too hard or impossible. To learn the area of a lake, one can throw points on a map at random and see what share of them falls into the water. This is how weather risks, prices of options and the reliability of bridges are estimated. The game programs that beat champions at Go relied on it too."
lessons:
  - url: /blog/2026/ai-crypto-trading/
    why: "How a trading strategy is checked against chance"
sources:
  - "Metropolis, N., & Ulam, S. (1949). [The Monte Carlo method](https://doi.org/10.1080/01621459.1949.10483310). Journal of the American Statistical Association, 44(247), 335–341."
  - "Eckhardt, R. (1987). [Stan Ulam, John von Neumann, and the Monte Carlo method](https://permalink.lanl.gov/object/tr?what=info:lanl-repo/lareport/LA-UR-88-9068). Los Alamos Science, 15, 131–137."
  - "Silver, D., Huang, A., Maddison, C. J., et al. (2016). [Mastering the game of Go with deep neural networks and tree search](https://doi.org/10.1038/nature16961). Nature, 529, 484–489."
near: [law-of-large-numbers, markov-chain, dropout, curse-of-dimensionality]
og_image: https://modelsofmind.com/assets/img/glossary/card-monte-carlo.png
og_image_alt: "Monte Carlo method, answers found by random trials"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/monte-carlo.liquid %}

## A game of patience

In 1946 the mathematician Stanislaw Ulam was recovering from an illness and playing patience. He wondered how often a layout comes out. He tried to calculate it with formulas and gave up. Then he thought that it would be simpler to deal a hundred times and count the successes.

Computers had just appeared, and Ulam told John von Neumann about the idea. Together with Nicholas Metropolis they used it to calculate how neutrons move through matter. The work was secret and needed a code name. They called it Monte Carlo, after the casino where Ulam’s uncle liked to play.

## Two aces side by side

Let us take a similar question. A deck of 52 cards has been shuffled. How probable is it that somewhere in it two aces lie next to each other?

```python
import random

random.seed(0)

def neighbours():
    """Shuffle a deck and look whether two aces lie side by side."""
    deck = [1] * 4 + [0] * 48
    random.shuffle(deck)
    return any(a and b for a, b in zip(deck, deck[1:]))

hits = 0
for trial in range(1, 1_000_001):
    hits += neighbours()
    if trial in (100, 10_000, 1_000_000):
        print(f"decks {trial:>9,}   two aces together in {hits / trial:.2%}")

from math import comb
print(f"exact answer                             {1 - comb(49, 4) / comb(52, 4):.2%}")
```

<pre class="gl-out" markdown="0"><code>decks       100   two aces together in 22.00%
decks    10,000   two aces together in 21.50%
decks 1,000,000   two aces together in 21.73%
exact answer                             21.74%</code></pre>

A hundred decks give 22%, ten thousand 21.5%, a million 21.73%. The exact answer is 21.74%, and it is written in the last line. Here a formula exists, but it still has to be found. The random trials needed only a few lines of code.

## How the error falls

The [law of large numbers](/glossary/law-of-large-numbers/) is at work here. The error falls as the square root of the number of trials, so one more correct digit costs a hundred times more trials.

This looks slow, but there is one great advantage. The speed doesn’t depend on how many quantities the task has. To calculate a volume with a grid in 100 dimensions, one would need more points than there are atoms in the universe, as the page about the [curse of dimensionality](/glossary/curse-of-dimensionality/) shows. Random points work there just as well as on a map of a lake.

## Where it is used in AI

**Games.** AlphaGo beat Lee Sedol in 2016 with the help of a search. The program plays many continuations of a game to the end, choosing the moves partly by chance, and looks at the more promising ones more often.

**Checking a strategy.** If a trading robot has earned 10%, one lets a thousand robots trade at random on the same prices. If a hundred of them did better, there is nothing to be proud of.

**Doubt of a network.** [Dropout](/glossary/dropout/), which switches off random cells of the network, is left on, and the same question is asked many times. If the answers scatter, the network isn’t sure.

**Learning with chance inside.** When the exact gradient can’t be calculated, as in [diffusion models](/glossary/diffusion-model/), one takes a few random cases and averages them.

## What to be careful about

The result is only as good as the picture of the world from which the random cases are taken. If this picture is wrong, a million trials will give a very exact wrong answer. Rare events are also dangerous. In a thousand random years there may be no great flood at all, and it will seem that there are no floods.
