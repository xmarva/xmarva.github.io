---
layout: term
permalink: /glossary/executive-function/
term: executive-function
title: "Executive function"
aka: "Cognitive control"
seo_title: "Executive function, how the brain holds back a habit"
seo_description: "Executive functions keep a goal in mind, hold back habits and switch between tasks. The Stroop test with a model in Python, three main skills, and training."
answer: "Executive functions are the skills by which a person controls their own behaviour. There are three main ones: holding back a habit or an impulse, keeping the task in mind and switching to something else. They depend largely on the prefrontal cortex and need effort, so they weaken when you are tired or in a hurry."
lessons:
  - url: /blog/2025/creative-ai/
    why: "How the brain weighs ideas and chooses among them"
sources:
  - "Stroop, J. R. (1935). [Studies of interference in serial verbal reactions](https://doi.org/10.1037/h0054651). Journal of Experimental Psychology, 18(6), 643–662."
  - "Miyake, A., Friedman, N. P., Emerson, M. J., et al. (2000). [The unity and diversity of executive functions and their contributions to complex \"Frontal Lobe\" tasks: a latent variable analysis](https://doi.org/10.1006/cogp.1999.0734). Cognitive Psychology, 41(1), 49–100."
  - "Diamond, A. (2013). [Executive functions](https://doi.org/10.1146/annurev-psych-113011-143750). Annual Review of Psychology, 64, 135–168."
  - "McKenzie, I. R., Lyzhov, A., Pieler, M., et al. (2023). [Inverse scaling: when bigger isn’t better](https://arxiv.org/abs/2306.09479). TMLR."
near: [prefrontal-cortex, working-memory, selective-attention, default-mode-network]
og_image: https://modelsofmind.com/assets/img/glossary/card-executive-function.png
og_image_alt: "Executive function, how the brain holds back a habit"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/executive-function.liquid %}

## A test with coloured words

The word “red” is written in blue ink. Name the colour of the ink. You want to say “red”, and it takes an effort to say “blue”.

In 1935 John Ridley Stroop asked students to name the colours of a hundred such words. With plain coloured squares it took them 63 seconds, and with the words 110. Nobody was asked to read, but reading can’t be switched off.

## Two paths in one head

Reading is a habit of many years, and it goes along a wide road. Naming colours is a rare exercise, and its path is narrow. Let us make a small model. Both paths push their answer forward, two different answers hinder each other, and the goal “name the colour” weakens the habit of reading.

```python
READING, NAMING = 1.0, 0.4                              # a habit of many years and a rare exercise

def answer(word, ink, goal):
    """Both paths push towards their own answer until one of them collects enough."""
    score, moment = {}, 0
    while max(score.values(), default=0) < 10:
        moment += 1
        score[word] = score.get(word, 0) + READING * (0.2 if goal else 1)   # the goal weakens the habit
        score[ink] = score.get(ink, 0) + NAMING
        if len(score) == 2:                                                 # two answers get in each other's way
            score = {k: max(v - 0.15, 0) for k, v in score.items()}
    return max(score, key=score.get), moment

for word, ink in (("red", "red"), ("red", "blue")):
    for goal in (True, False):
        said, moments = answer(word, ink, goal)
        print(f'the word "{word}" in {ink:4s} ink, goal kept: {"yes" if goal else "no ":3s} says {said}, {moments} moments')
```

<pre class="gl-out" markdown="0"><code>the word "red" in red  ink, goal kept: yes says red, 17 moments
the word "red" in red  ink, goal kept: no  says red, 8 moments
the word "red" in blue ink, goal kept: yes says blue, 40 moments
the word "red" in blue ink, goal kept: no  says red, 12 moments</code></pre>

When the goal is kept, the answer is right, but with a mismatched word it takes 40 steps instead of 17. When the goal is forgotten, the answer comes fast and is wrong. The strengths of the paths were chosen for the example, but real people behave in the same way.

## Three skills

In 2000 Akira Miyake and his colleagues gave 137 students a set of tests and looked at which results go together. Three skills stood out: holding back, updating what is kept in [working memory](/glossary/working-memory/) and switching between tasks. They are related but separate. A person may be good at one and worse at another.

We use them all the time. You hold back a sharp word. You keep three things in mind on the way to the shop. You answer a message and go back to where you left off.

They all depend largely on the [prefrontal cortex](/glossary/prefrontal-cortex/). It matures late, and this is why such things are harder for children.

## Can they be trained?

One can get better at a particular exercise fast. But this hardly carries over to life. Games “for the brain” teach you to play those games. Enough sleep, sport and habits that make the choice for you help more. If the phone is in another room, there is nothing to hold back.

## Do programs have them?

Language models have a habit of their own, too. Ask a model to finish a famous quotation with a new ending, and it may still give the familiar one. In tests of this kind large models sometimes did worse than small ones, because they knew the quotations better. It is the same trap as with the coloured words.
