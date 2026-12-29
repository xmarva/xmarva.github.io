---
layout: term
permalink: /glossary/prisoners-dilemma/
term: prisoners-dilemma
title: Prisoner’s dilemma
aka: The game of Flood and Dresher
seo_title: Prisoner’s dilemma, play it against tit for tat
seo_description: "The prisoner’s dilemma you can play. Why it pays both to betray, what repetition changes and how tit for tat won Axelrod’s tournament."
answer: Two people decide separately whether to cooperate or betray. Whatever the other one does, betrayal pays better, so both betray, and both end up worse off. A way out appears when they are going to meet again.
play:
  partners:
    - { id: tit, name: Tit for tat }
    - { id: grudger, name: Grudger }
    - { id: defector, name: Traitor }
    - { id: stranger, name: Stranger }
  you: you
  they: partner
  start: "Your move. I won’t say how many rounds there are, or you would betray in the last one."
  cooperate: Cooperate
  defect: Betray
  again: Play again
  CC: You both cooperated, 3 points each.
  CD: "You were betrayed. You get 0, your partner 5."
  DC: "You betrayed someone who trusted you. You get 5, they get 0."
  DD: "You both betrayed, 1 point each."
  was: "The stranger was playing “{name}”."
  peaceful: "Ten rounds without a betrayal, 30 points each. Together you can’t earn more."
  less: The rounds are over. By betraying each other you both fell short of 30.
  more: "The rounds are over. You got more than 30, at someone else’s expense. In the long run that stops paying."
  used: "The rounds are over. Your partner got more than 30, all of it at your expense."
  hopeless: "The rounds are over. There is no making peace with someone who always betrays."
  yours: Your points
  theirs: Partner’s points
  peace: If both had cooperated
  note: The points are those of Robert Axelrod’s tournament. A light cell is cooperation, a red one is betrayal.
lessons:
  - url: /blog/2026/game-theory-ethics/
    why: "From Hobbes and Hume to Axelrod’s tournament, and what is left of morality"
sources:
  - "Flood, M. M. (1952). [Some experimental games](https://www.rand.org/pubs/research_memoranda/RM789-1.html). RAND Research Memorandum RM-789-1."
  - "Axelrod, R. (1980). [Effective choice in the prisoner’s dilemma](https://doi.org/10.1177/002200278002400101). *Journal of Conflict Resolution*, 24(1), 3–25."
  - "Axelrod, R., & Hamilton, W. D. (1981). [The evolution of cooperation](https://doi.org/10.1126/science.7466396). *Science*, 211(4489), 1390–1396."
  - "Knight, V., Campbell, O., Harper, M., Gaffney, T. J., & Glynatsi, N. E. (2025). [Reviving, reproducing, and revisiting Axelrod’s second tournament](https://arxiv.org/abs/2510.15438). arXiv."
near: [nash-equilibrium, tit-for-tat, shadow-of-the-future, stag-hunt]
og_image: https://modelsofmind.com/assets/img/glossary/card-prisoners-dilemma.png
og_image_alt: Prisoner’s dilemma, play it against tit for tat
last_modified_at: 2026-12-29
---

{% include glossary/prisoners-dilemma.liquid %}

## Why it pays to betray

The cells hold your points.

| | The other cooperates | The other betrays |
|---|---|---|
| You cooperate | 3 | 0 |
| You betray | 5 | 1 |

Compare the rows. If the other cooperates, betrayal gives 5 instead of 3. If the other betrays, it gives 1 instead of 0. The reasoning is flawless, both go through it, and both leave with one point when they could have had three. This is called a Nash equilibrium. Neither of them can do better by changing only their own choice.

Any numbers make a dilemma as long as they keep their order. The most is earned by betraying someone who cooperates. This is the temptation, $$T$$, here 5. Next come the reward for cooperating together, $$R$$, here 3, and the punishment for betraying each other, $$P$$, here 1. The one who was betrayed gets the least, $$S$$, here 0.

$$T > R > P > S$$

## What the future changes

Suppose that after each round there is another one with probability $$w$$. Then betrayal pays today, and the bill comes tomorrow. With a partner who answers in kind it is better to cooperate if

$$w \ge \max\left(\frac{T - R}{T - P},\ \frac{T - R}{R - S}\right) = \frac{2}{3}$$

So it pays to cooperate if the next round comes with a probability of at least two thirds. The influence of future meetings on today’s choice was called the shadow of the future by Robert Axelrod. We keep our word to a neighbour more readily than to a stranger on a train.

```python
PAYS = {"CC": 3, "CD": 0, "DC": 5, "DD": 1}  # me first, then you

tit_for_tat = lambda mine, yours: yours[-1] if yours else "C"
always_defect = lambda mine, yours: "D"
grudger = lambda mine, yours: "D" if "D" in yours else "C"

def match(a, b, rounds=200):
    A, B = "", ""
    for _ in range(rounds):
        A, B = A + a(A, B), B + b(B, A)
    return sum(PAYS[x + y] for x, y in zip(A, B))

players = {"tit for tat": tit_for_tat, "always defect": always_defect, "grudger": grudger}
for name, one in players.items():
    print(f"{name}: {sum(match(one, other) for other in players.values())}")
```

<pre class="gl-out" markdown="0"><code>tit for tat: 1399
always defect: 608
grudger: 1399</code></pre>

Each of the three strategies played 200 rounds with every one of them, itself included. On the right is the sum of its points. Tit for tat repeats the partner’s last move. Always defect betrays every time. Grudger cooperates until the first betrayal and then betrays to the end.

## Who won the tournament

Axelrod asked scholars to send in programs and set them against each other. The shortest one won, “tit for tat” by the psychologist Anatol Rapoport. It begins with trust and then repeats its partner’s last move. For the second tournament 62 programs arrived, everyone knew whom they had to beat, and it won again. When that tournament was recently replayed 25,000 times, it came first in about 63% of them.

It can never beat its partner in a single match. It wins by getting on with most of them.

## Where the prisoners came from

The game was invented in 1950 by Merrill Flood and Melvin Dresher of the RAND Corporation. The prisoners, questioned in separate cells, were added by Albert Tucker when he was explaining it to psychologists, and they have been sitting there ever since.
