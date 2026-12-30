---
layout: term
permalink: /glossary/selective-attention/
term: selective-attention
title: "Selective attention"
aka: "Cocktail party effect"
seo_title: "Selective attention, how the brain picks one voice"
seo_description: "Selective attention strengthens one thing and holds back the rest. The cocktail party, the gorilla that half of people miss, and attention in a transformer."
answer: "Selective attention is the ability to pick one thing out of many and hold back the rest. It lets you follow one voice in a noisy room. The price is high. What attention hasn’t reached may go unnoticed, even if you look straight at it."
lessons:
  - url: /blog/2026/cognitive-science-05-attention-binding/
    why: "How the brain binds the features of a thing and what attention does there"
sources:
  - "Cherry, E. C. (1953). [Some experiments on the recognition of speech, with one and with two ears](https://doi.org/10.1121/1.1907229). The Journal of the Acoustical Society of America, 25(5), 975–979."
  - "Moray, N. (1959). [Attention in dichotic listening: affective cues and the influence of instructions](https://doi.org/10.1080/17470215908416289). Quarterly Journal of Experimental Psychology, 11(1), 56–60."
  - "Simons, D. J., & Chabris, C. F. (1999). [Gorillas in our midst: sustained inattentional blindness for dynamic events](https://doi.org/10.1068/p281059). Perception, 28(9), 1059–1074."
  - "Drew, T., Võ, M. L., & Wolfe, J. M. (2013). [The invisible gorilla strikes again: sustained inattentional blindness in expert observers](https://doi.org/10.1177/0956797613479386). Psychological Science, 24(9), 1848–1853."
  - "Moran, J., & Desimone, R. (1985). [Selective attention gates visual processing in the extrastriate cortex](https://doi.org/10.1126/science.4023713). Science, 229(4715), 782–784."
near: [visual-search, self-attention, thalamus, working-memory]
og_image: https://modelsofmind.com/assets/img/glossary/card-selective-attention.png
og_image_alt: "Selective attention, how the brain picks one voice"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/selective-attention.liquid %}

## A voice at a party

Dozens of people are talking in a room, and you hear the one you are talking with. In 1953 Colin Cherry wanted to know what becomes of the other voices. He gave people headphones with a different text in each ear and asked them to repeat one of them aloud.

They could do it. But when asked about the other text, they knew only that there had been a voice. Many didn’t notice that the speaker had switched to another language. They did notice when a man’s voice gave way to a woman’s.

A few years later Neville Moray put the listener’s name into the text that was to be ignored. About a third of people heard it. So the brain does look through what we don’t listen to, and lets important things in.

## The gorilla that half of the viewers missed

In 1999 Daniel Simons and Christopher Chabris showed a film in which people pass a ball to one another. The viewers had to count the passes. In the middle a person in a gorilla costume walks on, beats their chest and leaves. About half of the viewers saw nothing of the kind.

Experience doesn’t save one from this. In 2013 a small picture of a gorilla was added to a scan of the lungs, and radiologists were asked to look for signs of a tumour. Out of 24 doctors 20 didn’t notice it, although most of them had looked straight at it.

This is why it is dangerous to talk on the phone at the wheel. The eyes are on the road, but the attention isn’t.

## What happens in the cells

In 1985 Jeffrey Moran and Robert Desimone put two objects before a monkey, and both fell within the field of view of one cell of the cortex. When the monkey attended to one of them, the cell answered as if the other had almost vanished. The picture in the eye hadn’t changed. Only the attention had.

## Attention in a transformer

In language models there is also something called [attention](/glossary/self-attention/). For each word the model calculates how much it should take from every other word.

The name is the same, but the workings are different. A model looks at all the words at the same time and can have dozens of attentions at once. A person has a narrow channel, and it is hard for them to follow two conversations. What they have in common is the main idea of taking more from what is important now.
