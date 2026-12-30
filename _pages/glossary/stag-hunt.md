---
layout: term
permalink: /glossary/stag-hunt/
term: stag-hunt
title: "Stag hunt"
aka: "Assurance game, trust dilemma"
seo_title: "Stag hunt, the game about trusting others"
seo_description: "The stag hunt is a game where working together pays most, but only if the others join in. Rousseau’s story, a table, and a village simulated in Python."
answer: "The stag hunt is a game about trust. Two hunters can catch a stag only together, while each can catch a hare alone. The stag is better for both. But if you go for the stag and your partner turns aside after a hare, you go home with nothing. So the choice depends on what you expect of the other person. In another well-known game, the prisoner’s dilemma, betraying a partner pays. Here nobody gains by it, and people fail to cooperate only because they aren’t sure of each other. The story was told by Jean-Jacques Rousseau in 1755."
draw:
  label: "How many of 100 villagers go for the stag year by year. If 80 begin, then 90, 100, 100, 100. If 70 begin, then 60, 50, 40, 30."
  cells:
    - { name: "80 at first", cells: ["+90", "+100", "+100", "+100"] }
    - { name: "70 at first", cells: ["-60", "-50", "-40", "-30"] }
  note: "How many of a hundred villagers go for the stag in each of the next four years. Each year ten people move over to what pays better. A small difference at the beginning leads to opposite results."
lessons:
  - url: /blog/2026/game-theory-ethics/
    why: "Why Brian Skyrms sees a model of the social contract in the stag hunt"
sources:
  - "Rousseau, J.-J. (1755). [A discourse upon the origin and the foundation of the inequality among mankind](https://www.gutenberg.org/ebooks/11136). Project Gutenberg."
  - "Skyrms, B. (2003). [The stag hunt and the evolution of social structure](https://doi.org/10.1017/CBO9781139165228). Cambridge University Press."
near: [nash-equilibrium, prisoners-dilemma, social-contract, shadow-of-the-future]
og_image: https://modelsofmind.com/assets/img/glossary/card-stag-hunt.png
og_image_alt: "Stag hunt, the game about trusting others"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## The table

Let a stag be worth 4 points to each of the two and a hare 3. Here is what you get.

| | The other goes for the stag | The other goes for a hare |
|---|---|---|
| You go for the stag | 4 | 0 |
| You go for a hare | 3 | 3 |

If you are sure of the other hunter, go for the stag, because 4 is more than 3. If you aren’t, take a hare, since 3 is more than 0. Both decisions are sensible. It is all about what you expect.

There are two [Nash equilibria](/glossary/nash-equilibrium/) here, that is, states that nobody wants to leave alone. In one everybody hunts stags together, and in the other everybody catches hares. The first is better, the second is safer.

## A village and its habits

How sure do you have to be? Suppose the other comes for the stag with a probability $$p$$. Then going for the stag brings $$4p$$ points on average, and a hare always brings 3. The stag pays if $$4p > 3$$, that is, if $$p$$ is above 75%.

Now imagine a village of a hundred people. They meet in random pairs, and each year ten people move over to what paid better.

```python
def village(hunters, years=12, people=100):                  # how many of 100 villagers go for the stag
    story = [hunters]
    for _ in range(years):
        trust = hunters / people                             # the chance that your partner will come for the stag too
        stag, hare = 4 * trust, 3                            # a stag needs two, a hare can be caught alone
        hunters += 10 if stag > hare else -10                # each year ten people take up what pays better
        hunters = max(0, min(people, hunters))
        story.append(hunters)
    return story

for start in (80, 70):
    print("start", start, "->", *village(start)[1:9])
```

<pre class="gl-out" markdown="0"><code>start 80 -&gt; 90 100 100 100 100 100 100 100
start 70 -&gt; 60 50 40 30 20 10 0 0</code></pre>

Each line shows how many of the villagers went for the stag at the start (*start*) and then in each of the following eight years.

When 80 of them began, stag hunters met each other often enough, and soon everybody was hunting stags. When 70 began, too many came home with nothing, and after seven years nobody went for the stag any more. The people in both villages are the same, and the points are the same. Only the beginning is different.

## The same thing in life

- **A strike.** It succeeds if almost everybody takes part. A few people alone only lose their wages.
- **A new messenger.** It may be better than the old one, but there is no point in moving there alone.
- **A run on a bank.** A bank doesn’t keep everybody’s money in the building, it lends most of it out. While everybody trusts the bank, the money is safe. If you expect the others to run for their money, it makes sense to run too.

## What helps people agree

Here words help. In the prisoner’s dilemma a promise isn’t worth much, since it still pays to break it. In the stag hunt it doesn’t pay to break it if you are believed. That is why agreements, signals and the example of those who go first work well.

It also helps to lower the risk. Suppose the village gives 1 point from the common stock to anyone who went for the stag in vain. Then going for the stag pays if the partner comes with a probability above 67%, where more than 75% was needed before.

The philosopher Brian Skyrms proposed studying the origin of society first of all through this game. In his view, the main difficulty of a [social contract](/glossary/social-contract/) is to move from a safe but poor life apart to a richer one together.
