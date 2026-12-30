---
layout: term
permalink: /glossary/tit-for-tat/
term: tit-for-tat
title: "Tit for tat"
aka: "TFT, reciprocity strategy"
seo_title: "Tit for tat, the simple strategy that won"
seo_description: "Tit for tat cooperates first and then repeats the other player’s last move. How it won Axelrod’s tournaments, and what one misunderstanding does to it."
answer: "Tit for tat is a strategy for games that are played many times with the same partner. Begin with trust, and then do what your partner did last time. If they cooperated, you cooperate. If they betrayed you, you betray once in reply. Around 1980 the political scientist Robert Axelrod held two tournaments for computer programs, and this short rule won both, although many of its rivals were much more cunning. It has a weak spot too. If one of the two makes a mistake by accident, they may go on punishing each other without end."
draw:
  label: "Fourteen rounds of two players who follow tit for tat. In the fifth round Ann betrays by mistake, and after that they betray each other in turn to the end."
  strips:
    - { name: "Ann", cells: ["-", "-", "-", "-", "+", "-", "+", "-", "+", "-", "+", "-", "+", "-"] }
    - { name: "Bob", cells: ["-", "-", "-", "-", "-", "+", "-", "+", "-", "+", "-", "+", "-", "+"] }
  note: "Fourteen rounds, from left to right. Both play tit for tat. A bright cell is a betrayal. In round five Ann made a mistake, and since then they have been answering each other in turn."
lessons:
  - url: /blog/2026/game-theory-ethics/
    why: "A tournament of twelve strategies and what a moral philosopher sees in it"
sources:
  - "Axelrod, R. (1980). [Effective choice in the prisoner’s dilemma](https://doi.org/10.1177/002200278002400101). Journal of Conflict Resolution, 24(1), 3–25."
  - "Axelrod, R. (1980). [More effective choice in the prisoner’s dilemma](https://doi.org/10.1177/002200278002400301). Journal of Conflict Resolution, 24(3), 379–403."
  - "Nowak, M., & Sigmund, K. (1992). [Tit for tat in heterogeneous populations](https://doi.org/10.1038/355250a0). Nature, 355, 250–253."
  - "Knight, V., Campbell, O., Harper, M., Gaffney, T. J., & Glynatsi, N. E. (2025). [Reviving, reproducing, and revisiting Axelrod’s second tournament](https://arxiv.org/abs/2510.15438). arXiv."
near: [prisoners-dilemma, shadow-of-the-future, nash-equilibrium, stag-hunt]
og_image: https://modelsofmind.com/assets/img/glossary/card-tit-for-tat.png
og_image_alt: "Tit for tat, the simple strategy that won"
last_modified_at: 2026-12-30
---

{% include glossary/still.liquid %}

## Why such a simple rule wins

The game is the [prisoner’s dilemma](/glossary/prisoners-dilemma/). In each round two people decide whether to cooperate or betray. Together they earn more by cooperating, but betrayal is more profitable for each one separately. If the game is repeated many times, it matters how you answer your partner’s moves.

Axelrod invited scholars to send in programs and had each one play against all the others. Then he looked at what the successful ones had in common. He found four qualities, and tit for tat has all of them.

- **It is nice.** It never betrays first.
- **It is firm.** It answers a betrayal at once, so taking advantage of it doesn’t pay.
- **It forgives.** As soon as the partner cooperates again, it forgets the past.
- **It is clear.** A partner quickly understands how it behaves and what to expect.

In a single match, that is, in all the rounds with one partner, it never gets more points than the partner, since it never betrays first. It won the tournament by the sum of points over all the matches, because with most of its partners it managed to cooperate.

## One mistake

In life people mishear and misunderstand each other. Suppose Ann and Bob both follow this rule, and once Ann presses the wrong button. In the program `+` is cooperation and `-` is betrayal.

```python
import random

def tit_for_tat(partner):
    return partner[-1] if partner else "+"

def generous(partner):                                       # forgives one betrayal out of three
    if partner and partner[-1] == "-" and random.random() < 1 / 3:
        return "+"
    return tit_for_tat(partner)

def play(rule, rounds=14, slip=4):
    ann, bob = "", ""
    for r in range(rounds):
        a, b = rule(bob), rule(ann)
        if r == slip:
            a = "-"                                          # Ann meant to cooperate, but something went wrong
        ann, bob = ann + a, bob + b
    return ann, bob

random.seed(0)
for rule in (tit_for_tat, generous):
    ann, bob = play(rule)
    print(rule.__name__)
    print("  Ann", ann)
    print("  Bob", bob)
```

<pre class="gl-out" markdown="0"><code>tit_for_tat
  Ann ++++-+-+-+-+-+
  Bob +++++-+-+-+-+-
generous
  Ann ++++-+-+++++++
  Bob +++++-+-++++++</code></pre>

The first pair plays tit for tat. In the fifth round Ann betrays by accident. Bob answers with a betrayal, Ann answers his answer, and so it goes on to the end, although neither of them wanted a quarrel.

The second pair is a little more generous (*generous*). They reply to a betrayal in two cases out of three and let it pass in the third. After the mistake there are two betrayals from Bob and one from Ann. Ann forgives Bob’s second one, and both cooperate again.

## How much to forgive

If you forgive too rarely, a quarrel drags on. If you forgive too often, it pays the other player to betray you and wait for forgiveness. In Axelrod’s tournament both players got 3 points for cooperating and 1 for betraying each other, and if one betrayed a partner who trusted them, the betrayer got 5 and the partner 0. For these points mathematicians have worked out the limit. One betrayal in three may be forgiven, and it still doesn’t pay anybody to abuse this.

The more a betrayer gains, the less often one should forgive.

## Is it always the best?

No. How well a strategy does depends on who else is playing. In 2025 researchers got the surviving programs of the second tournament working again and repeated it 25,000 times. Tit for tat came first in about 63% of the runs. Against someone who always betrays it ends up slightly behind, because it trusts them in the first round.

And it needs future meetings. If you see a person for the first and last time, there will be no one to answer. More on this on the page about the [shadow of the future](/glossary/shadow-of-the-future/).
