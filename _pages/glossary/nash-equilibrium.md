---
layout: term
permalink: /glossary/nash-equilibrium/
term: nash-equilibrium
title: "Nash equilibrium"
aka: "Strategic equilibrium"
seo_title: "Nash equilibrium in simple words, with examples"
seo_description: "A Nash equilibrium is a state in which nobody gains by changing their choice alone. Traffic, rock-paper-scissors, betrayal, and a search for it in Python."
answer: "A Nash equilibrium is a state of a game in which nobody gains by changing their choice alone while the others keep to theirs. For example, everyone drives on the right. For any one driver it makes no sense to move to the left, so the order holds without a police officer on every corner. An equilibrium isn’t always good. Sometimes everybody is stuck in a bad state from which nobody can get out alone. The mathematician John Nash proved in 1950 that such a state exists in any game with a finite number of players and moves, if choosing at random is allowed."
draw:
  label: "Two cars meet on a narrow road. Left and left is an equilibrium, right and right is an equilibrium, left and right is not."
  cells:
    - { name: "stable", cells: ["+each on their left", "+each on their right"] }
    - { name: "not stable", cells: ["-one left, the other right"] }
  note: "Two cars drive towards each other. They pass each other safely if each driver keeps to their own left, or each to their own right. Then neither of them wants to change sides alone."
lessons:
  - url: /blog/2026/game-theory-ethics/
    why: "How this state looks in the prisoner’s dilemma and in the stag hunt"
sources:
  - "Nash, J. F. (1950). [Equilibrium points in n-person games](https://doi.org/10.1073/pnas.36.1.48). PNAS, 36(1), 48–49."
  - "Goodfellow, I. J., Pouget-Abadie, J., Mirza, M., et al. (2014). [Generative adversarial networks](https://arxiv.org/abs/1406.2661). arXiv."
near: [prisoners-dilemma, stag-hunt, tit-for-tat, social-contract]
og_image: https://modelsofmind.com/assets/img/glossary/card-nash-equilibrium.png
og_image_alt: "Nash equilibrium in simple words, with examples"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How to find it

In game theory a game is any situation in which each person’s result also depends on what the others choose. To find an equilibrium, ask each player one question. Knowing what the others have chosen, would you like to change your move? If everybody answers “no”, it is an equilibrium.

The program below asks this question about every pair of moves in three games.

- **Two cars** (*two cars*) meet on a narrow road. Each driver keeps left or right. If both keep to their own left, or both to their own right, they pass each other and get one point each. If one chooses left and the other right, nobody gets through.
- **Two accomplices** (*prisoners*) decide whether to trust or to betray. If both trust, they get 3 points each. If only one betrays, that one gets 5 and the other 0. If both betray, they get 1 each. This game is called the [prisoner’s dilemma](/glossary/prisoners-dilemma/).
- **A game with coins** (*coin game*). Each puts down a coin. If the sides are the same, the first player wins, and if they are different, the second.

```python
from itertools import product

games = {                                                    # my points and yours for every pair of moves
    "two cars": {("left", "left"): (1, 1), ("left", "right"): (0, 0),
                 ("right", "left"): (0, 0), ("right", "right"): (1, 1)},
    "prisoners": {("trust", "trust"): (3, 3), ("trust", "betray"): (0, 5),
                  ("betray", "trust"): (5, 0), ("betray", "betray"): (1, 1)},
    "coin game": {("heads", "heads"): (1, 0), ("heads", "tails"): (0, 1),
                  ("tails", "heads"): (0, 1), ("tails", "tails"): (1, 0)},
}

def stable(game, a, b):                                      # can either player gain by changing their own move alone?
    moves = {x for x, _ in game}
    mine = all(game[other, b][0] <= game[a, b][0] for other in moves)
    yours = all(game[a, other][1] <= game[a, b][1] for other in moves)
    return mine and yours

for name, game in games.items():
    found = [f"{a} + {b}" for a, b in game if stable(game, a, b)]
    print(f"{name:10}", ", ".join(found) or "none")
```

<pre class="gl-out" markdown="0"><code>two cars   left + left, right + right
prisoners  betray + betray
coin game  none</code></pre>

The cars have two equilibria, left with left and right with right. The game itself doesn’t say which to choose. People agree on it, and in different countries they have agreed differently.

The accomplices have one, and it is a bad one. Both betray and get 1 point each, although they would have 3 each if they trusted each other.

In the coin game there is none. Whichever way the coins lie, one of the two has lost and would like to turn theirs over.

## If there is no stable pair

In the coin game one can choose at random. Toss the coin honestly, and your opponent has no way to guess better than half of the time. If both do this, neither can win more often by choosing in some other way, so this is an equilibrium too. A way of playing in which the move is left to chance is called a *mixed strategy*.

Rock-paper-scissors works in the same way. The stable way to play is to show each of the three with a probability of one third.

This is what Nash’s theorem says. In a game with a finite number of players and moves an equilibrium always exists, as long as players may leave the choice to chance. The proof took a little more than a page, and in 1994 Nash shared the Nobel Prize in economics with John Harsanyi and Reinhard Selten for work on equilibria in games.

## What it doesn’t promise

- **That it is good for everyone.** In an arms race it is dangerous for each side to stop alone, and both spend more and more money.
- **That it is the only one.** There may be many equilibria, as with the sides of the road.
- **That people will get there.** For this they have to understand the game and expect the same understanding from the others. In experiments people often play differently, especially the first time.

## Where it turns up in machine learning

In 2014 a way was proposed to train two neural networks against each other. One draws fake pictures, the other tries to tell them from real ones. The aim of the training is an equilibrium, in which the pictures are so good that the second network can only answer at random. Such pairs are called generative adversarial networks, or GANs. In practice the training often went round in circles and didn’t reach this state.

The same idea is used in programs for poker. Their play is brought close to an equilibrium, so that no opponent can find a weak spot in it.
