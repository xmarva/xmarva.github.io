---
layout: term
permalink: /glossary/visual-search/
term: visual-search
title: Visual search
aka: Pop-out effect, feature integration theory
seo_title: Visual search, why some things pop out and others hide
seo_description: "Anne Treisman’s visual search experiment, which you can take yourself. Why one difference is seen at once, why a pair has to be hunted for, and how AI does."
answer: The eye finds one red bar among grey ones at once, however many there are. But if it has to be red and upright, among red horizontal and grey upright ones, you have to look for it, and every extra bar takes time.
play:
  task: Find the red upright bar
  start: It is always there. Press it as fast as you can, twelve times.
  go: Start
  again: Once more
  ready: Look at the centre.
  round: "{n} of {all}"
  miss: Missed, keep looking.
  one: One difference
  both: A pair of them
  cost: "{n} ms per bar"
  done: The pair takes longer, and the more bars around it, the more it shows. The chart shows how long a search took among 4 bars and among 24.
  odd: No difference this time. Twelve searches are not many, so try again.
  note: The time is measured in your browser and goes nowhere. For the people in Jeremy Wolfe’s lab an extra bar cost 1 ms when there was one difference and 9 ms when it took a pair.
lessons:
  - url: /blog/2026/cognitive-science-05-attention-binding/
    why: "The whole experiment on data from 29 people, and the same task for a neural network"
sources:
  - "Treisman, A. M., & Gelade, G. (1980). [A feature-integration theory of attention](https://doi.org/10.1016/0010-0285%2880%2990005-5). *Cognitive Psychology*, 12(1), 97–136."
  - "Wolfe, J. M., Palmer, E. M., & Horowitz, T. S. (2010). [Reaction time distributions constrain models of visual search](https://doi.org/10.1016/j.visres.2009.11.002). *Vision Research*, 50(14), 1304–1311."
  - "Wolfe, J. M. (2021). [Guided Search 6.0: an updated model of visual search](https://doi.org/10.3758/s13423-020-01859-9). *Psychonomic Bulletin & Review*, 28(4), 1060–1092."
near: [binding-problem, working-memory, ventral-stream, vision-language-model]
og_image: https://modelsofmind.com/assets/img/glossary/card-visual-search.png
og_image_alt: Visual search, why some things pop out and others hide
last_modified_at: 2026-12-29
---

{% include glossary/visual-search.liquid %}

## What the experiments showed

Anne Treisman and Garry Gelade described this difference in 1980. Later Jeremy Wolfe and his colleagues collected about four thousand trials from each participant. Here is how many milliseconds one extra item adds.

| What to look for | It is there | It isn’t |
|---|---|---|
| A red bar among green ones | 1.1 | −0.6 |
| A red upright bar among red horizontal and green upright ones | 9.2 | 26.1 |
| A 2 among 5s | 43.1 | 95.3 |

Minus 0.6 means that extra objects didn’t slow the search down.

When the target is missing, everything has to be checked. When it is there, you reach it halfway through on average. So in the two lower rows the number on the right should be about twice the one on the left, and it is even larger.

## How Treisman explained it

The eye sorts colour, tilt and movement separately and over the whole field of view at once. That is why a single difference pops out. To know that red and upright belong to the same bar you need attention, and it visits places one by one. Treisman called this feature integration theory.

Later it turned out that there is no sharp line between the two kinds of search. Attention doesn’t have to visit the places blindly, since colour tells it where to look first.

## And a neural network?

Qwen3-VL, a neural network that can answer questions about pictures, was shown the same pictures and asked whether there was a red upright bar in them. It finds a single difference without a mistake, even among 48 bars. With a pair it copes as long as there are only three items, and from twelve on it does little better than a coin. It behaves like a person who was shown a picture that was taken away at once, before every place could be checked in turn.
