---
layout: term
permalink: /glossary/shadow-of-the-future/
term: shadow-of-the-future
title: "Shadow of the future"
aka: "Discount parameter, repeated games"
seo_title: "Shadow of the future, why we keep our word"
seo_description: "The shadow of the future is how much coming meetings influence what we do today. When honesty begins to pay, a small calculation, and a truce in the trenches."
answer: "The shadow of the future is the influence of coming meetings on what we do today. It is easier to cheat a person you will never see again than a neighbour, because the neighbour will remember. The more likely the next meeting is, the more a betrayal costs, and at some point it becomes more profitable to be honest even for someone who thinks only of themselves. Robert Axelrod brought the expression into use in the 1980s, when he was studying how people come to cooperate without a boss or a judge."
draw:
  label: "Points earned over the whole acquaintance if the next meeting comes with a probability of 90 percent. Honest 30, betraying every other time 26.3, always betraying 14."
  rows:
    - { name: "always honest", width: 100, text: "30" }
    - { name: "by turns", width: 88, text: "26.3", rest: true }
    - { name: "always betrays", width: 47, text: "14", rest: true }
  note: "How many points a player earns on average during the whole acquaintance if after each meeting there is another one with a probability of 90%. The partner answers betrayal with betrayal."
lessons:
  - url: /blog/2026/game-theory-ethics/
    why: "Hume’s farmers, the trenches of the First World War, and why repetition only makes cooperation possible"
sources:
  - "Axelrod, R., & Hamilton, W. D. (1981). [The evolution of cooperation](https://doi.org/10.1126/science.7466396). Science, 211(4489), 1390–1396."
  - "Hume, D. (1740). [A treatise of human nature, book 3, part 2, section 5](https://davidhume.org/texts/t/3/2/5). Hume Texts Online."
  - "Ashworth, T. (1980). [Trench warfare 1914–1918: the live and let live system](https://doi.org/10.1007/978-1-349-04356-9). Macmillan."
near: [tit-for-tat, prisoners-dilemma, social-contract, nash-equilibrium]
og_image: https://modelsofmind.com/assets/img/glossary/card-shadow-of-the-future.png
og_image_alt: "Shadow of the future, why we keep our word"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Two farmers

This example was invented by the philosopher David Hume in the 18th century. Imagine that you and I are farmers and neighbours. Your corn is ripe today, and mine will be ripe tomorrow. It would be good for both of us if I helped you today and you helped me tomorrow. But I don’t trust you, and I don’t go. Tomorrow you won’t come either, and both of us will lose part of the harvest.

But there will be a harvest next year too. If I help now, you have a reason to repay me, because in a year you will need help again. The future works as a guarantee, although nobody signed anything.

## When honesty begins to pay

Let us count this in points. The rules are those of the [prisoner’s dilemma](/glossary/prisoners-dilemma/). If both are honest, each gets 3 points in a round. If one cheats an honest partner, they get 5 and the partner 0. If both cheat, each gets 1.

Your partner plays [tit for tat](/glossary/tit-for-tat/), that is, repeats what you did last time. You can always be honest, always betray, or alternate, that is, betray once, make up the next time, and then betray again.

```python
print("next round  honest  traitor  by turns")
for w in (0.2, 0.5, 0.6, 0.7, 0.8, 0.9):                     # the chance that you will meet once more
    honest = 3 / (1 - w)                                     # 3 points in every round
    traitor = 5 + 1 * w / (1 - w)                            # 5 points once, then 1 in every round
    turns = 5 / (1 - w ** 2)                                 # betrays, makes up, betrays again: 5, 0, 5, 0 …
    print(f"{w:10.0%}  {honest:6.1f}  {traitor:7.1f}  {turns:8.1f}")
```

<pre class="gl-out" markdown="0"><code>next round  honest  traitor  by turns
       20%     3.8      5.2       5.2
       50%     6.0      6.0       6.7
       60%     7.5      6.5       7.8
       70%    10.0      7.3       9.8
       80%    15.0      9.0      13.9
       90%    30.0     14.0      26.3</code></pre>

On the left is the probability of one more meeting (*next round*). Then come the average points over the whole acquaintance for someone who is always honest (*honest*), who always betrays (*traitor*) and who alternates (*by turns*).

If another meeting is unlikely, 20%, it pays to betray. At 60% the cunning one who takes turns is still a little ahead. From about 67%, that is, two thirds, honesty is the most profitable of the three, and at 90% it is far ahead of constant betrayal. There are then ten meetings on average, and the honest player gets 3 points in each.

## A truce in the trenches

During the First World War the same British and German units stood opposite each other for weeks in the quiet parts of the front. Without any talks they began to spare each other. They fired at set hours and at places where there was nobody. Anyone who broke this order got an answer, and both sides knew that they would be there tomorrow too.

The commanders put an end to it by ordering raids on enemy trenches. Headquarters could check the results of a raid, so the soldiers could no longer just pretend to fight, and the truce fell apart. Not everyone agrees that this was a prisoner’s dilemma. The statistician Andrew Gelman pointed out that firing less was also safer for each soldier by himself, so there was little to gain from breaking the truce.

## When the future hardly matters

- **One-off deals.** It is easier to cheat a tourist who leaves tomorrow than a regular customer.
- **The last round.** If everybody knows that this is the last meeting, there is nothing to be afraid of. So it is better when the end isn’t known in advance.
- **Anonymity.** If nobody finds out who you are, a betrayal has no consequences.

This is why shops and websites have reviews and ratings. A buyer may never come back, but others will read what they wrote. So the seller has something to lose even in a one-off deal.

## What it doesn’t guarantee

A long future makes cooperation possible, but it doesn’t make it certain. If everybody around betrays and expects the same of you, it doesn’t pay to be honest alone, however many meetings there are ahead. Someone has to begin with trust.
