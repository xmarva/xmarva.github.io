---
layout: term
permalink: /glossary/social-contract/
term: social-contract
title: "Social contract"
aka: "Social contract theory, contractarianism"
seo_title: "Social contract, why we agree to obey rules"
seo_description: "The social contract is the idea that people accept common rules because life is worse without them. Hobbes, Locke and Rousseau, and an example with numbers."
answer: "The social contract is the idea that power and laws rest on the agreement of people. Each gives up a part of their freedom, for example the freedom to take what belongs to others, and in return gets safety and the help of the rest. Nobody signed a real contract. Today the idea is mostly used to test whether rules are fair, by asking whether free people would accept them if they were starting from scratch. The best-known versions belong to Thomas Hobbes, John Locke and Jean-Jacques Rousseau."
draw:
  label: "How many coins one of ten neighbours has. If everyone gives to the common well 20, if they alone don’t give 28, if nobody gives 10."
  rows:
    - { name: "everyone gives", width: 71, text: "20" }
    - { name: "I alone don’t", width: 100, text: "28", rest: true }
    - { name: "nobody gives", width: 36, text: "10", rest: true }
  note: "How many coins one of ten neighbours ends up with while there are no rules. It pays each of them not to give. If everybody thinks so, each ends up with 10 coins, although they could have had 20."
lessons:
  - url: /blog/2026/game-theory-ethics/
    why: "Hobbes through the eyes of game theory, and what a contract can’t explain"
sources:
  - "Hobbes, T. (1651). [Leviathan](https://www.gutenberg.org/ebooks/3207). Project Gutenberg."
  - "Locke, J. (1689). [Second treatise of government](https://www.gutenberg.org/ebooks/7370). Project Gutenberg."
  - "Rousseau, J.-J. (1762). [The social contract](https://www.gutenberg.org/ebooks/46333). Project Gutenberg."
  - "Hume, D. (1748). [Of the original contract](https://davidhume.org/texts/empl2/oc). Hume Texts Online."
  - "Rawls, J. (1971). A theory of justice. Harvard University Press."
near: [prisoners-dilemma, stag-hunt, shadow-of-the-future, nash-equilibrium]
og_image: https://modelsofmind.com/assets/img/glossary/card-social-contract.png
og_image_alt: "Social contract, why we agree to obey rules"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Ten neighbours and a well

Ten neighbours want to dig a common well. Each has 10 coins and can put all of them into the common pot or none. The benefit of the well is twice what was put in, and it is shared equally among all, including those who gave nothing.

Now let us add rules. The neighbours agree that each pays one coin to a guard, and the guard collects a fine of 12 coins from anyone who doesn’t give to the well.

```python
def coins(gives, others_giving, fine=0, guard=0):            # ten neighbours, each has 10 coins
    pot = 10 * (others_giving + gives) * 2                   # what is given to the common well doubles in value
    left = 0 if gives else 10
    return left + pot / 10 - guard - (0 if gives else fine)

print("                     no rules  contract")
for name, gives, others in (("everybody gives", True, 9), ("only I don't give", False, 9), ("nobody gives", False, 0)):
    print(f"{name:20} {coins(gives, others):8.0f}  {coins(gives, others, fine=12, guard=1):8.0f}")
```

<pre class="gl-out" markdown="0"><code>                     no rules  contract
everybody gives            20        19
only I don't give          28        15
nobody gives               10        -3</code></pre>

In the first column (*no rules*) is what you are left with without an agreement, and in the second (*contract*) with one.

Without rules it pays not to give. If the rest gave (*only I don’t give*), you keep your 10 coins and get another 18 from the well. The other nine put in 90, the benefit is twice as much, 180, and it is shared among ten. That makes 28 instead of 20. Everybody reasons in the same way, nobody gives (*nobody gives*), and each is left with 10.

With rules everything changes. The one who doesn’t give ends up with 15, and the one who gives like everybody else (*everybody gives*) with 19. It pays to give. If nobody gave, the fine and the guard would leave each of them 3 coins in debt, which is the −3 in the last line. When everybody gives, each loses one coin on the guard and the freedom not to take part, but ends up with 19 instead of 10.

The numbers are invented, but the structure is a real one. It is a [prisoner’s dilemma](/glossary/prisoners-dilemma/) for many people.

## Three philosophers, three contracts

| | What life is like without a government | What people agree to |
|---|---|---|
| Hobbes, 1651 | a war of all against all | to obey a strong ruler almost without conditions |
| Locke, 1689 | tolerable, but rights are badly protected | to a government that protects rights and may be replaced |
| Rousseau, 1762 | people were free, and inequality spoiled them | to obey laws they make together |

Hobbes wrote his book in Paris while England was going through a civil war, and any order seemed to him better than such a war. Locke held that a ruler who breaks the agreement loses the right to power. This thought was later used by the authors of the American Declaration of Independence.

## “But I didn’t sign anything”

David Hume raised this objection in the 18th century. Nearly all states, he wrote, arose from conquest or a seizure of power, and nobody asked the inhabitants. To say that a person agreed because they live here is like saying that a man who was carried aboard a ship asleep agreed to obey the captain, because he doesn’t jump into the sea and drown.

So today the contract is more often understood as a thought experiment. In 1971 John Rawls proposed imagining that people choose the rules without knowing who they will be in this society, rich or poor, healthy or ill. Which rules would you choose in their place? This is called the *veil of ignorance*.

## What is left out

- **Those who can’t agree.** Children, animals and future generations take no part in the contract, although the rules concern them too.
- **Where trust comes from.** A guard has to be paid and obeyed as well. Before there is a guard, people already need to trust each other a little. This is described better by another game, the [stag hunt](/glossary/stag-hunt/).
- **Whether it is good.** In the example with the well people agree because it pays. Whether a rule that pays everyone is also right is a separate question.
