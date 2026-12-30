---
layout: term
permalink: /glossary/circadian-rhythm/
term: circadian-rhythm
title: "Circadian rhythm"
aka: "Body clock, internal clock"
seo_title: "Circadian rhythm, how the clock inside a cell works"
seo_description: "Circadian rhythm is a cycle of about 24 hours that runs in every cell. A clock from one protein in Python, flies with a 19-hour day, and why light resets it."
answer: "Circadian rhythm is an inner cycle of about 24 hours, by which sleep, temperature, hormones and attention change. The body itself runs it, so it goes on even in the dark. Every morning light sets the clock right. The main clock is a small cluster of cells in the brain above the crossing of the optic nerves."
lessons:
  - url: /blog/2026/cognitive-science-02-biological-neuron/
    why: "How a living nerve cell works and what models leave out of it"
sources:
  - "Konopka, R. J., & Benzer, S. (1971). [Clock mutants of Drosophila melanogaster](https://doi.org/10.1073/pnas.68.9.2112). PNAS, 68(9), 2112–2116."
  - "Czeisler, C. A., Duffy, J. F., Shanahan, T. L., et al. (1999). [Stability, precision, and near-24-hour period of the human circadian pacemaker](https://doi.org/10.1126/science.284.5423.2177). Science, 284(5423), 2177–2181."
  - "Berson, D. M., Dunn, F. A., & Takao, M. (2002). [Phototransduction by retinal ganglion cells that set the circadian clock](https://doi.org/10.1126/science.1067262). Science, 295(5557), 1070–1073."
  - "Panda, S., Sato, T. K., Castrucci, A. M., et al. (2002). [Melanopsin (Opn4) requirement for normal light-induced circadian phase shifting](https://doi.org/10.1126/science.1076848). Science, 298(5601), 2213–2216."
  - "Nobel Prize Outreach (2017). [The Nobel Prize in Physiology or Medicine 2017](https://www.nobelprize.org/prizes/medicine/2017/summary/)."
near: [rem-sleep, neural-oscillations, memory-consolidation, neuron]
og_image: https://modelsofmind.com/assets/img/glossary/card-circadian-rhythm.png
og_image_alt: "Circadian rhythm, how the clock inside a cell works"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/circadian-rhythm.liquid %}

## A plant in a cupboard

In 1729 the French astronomer de Mairan noticed that a mimosa opens its leaves by day and folds them at night. He put it in a dark cupboard. The leaves went on opening in the morning and folding in the evening, although there was no sun.

So the plant has its own clock. Flies, mice, people and even some bacteria have clocks of their own too.

## Flies with a 19-hour day

In 1971 Ronald Konopka and Seymour Benzer found three unusual kinds of fruit flies. In some a day lasted 19 hours, in others 28, and in the third kind there was no rhythm at all. In all three the same gene was changed. The scientists who later found out how it works, Jeffrey Hall, Michael Rosbash and Michael Young, received a Nobel Prize in 2017.

## A clock from one protein

A cell makes a protein by the instructions of this gene. When there is a lot of it, the protein gets into the nucleus and forbids the making of itself. Its amount falls, the ban is lifted, and everything begins again.

What matters most is the delay. Between the order and its effect several hours pass. Without it the amount would simply settle at one level.

```python
delay, step = 8.8, 0.1                                  # hours between the order to make the protein and its effect
protein = [0.2] * int(delay / step)

for _ in range(int(24 * 20 / step)):
    old = protein[-int(delay / step)]                   # how much protein there was at that time
    protein.append(protein[-1] + step * (1 / (1 + (old / 0.5) ** 8) - 0.3 * protein[-1]))

tail = protein[-int(24 * 6 / step):]
peaks = [i for i in range(1, len(tail) - 1) if tail[i - 1] < tail[i] >= tail[i + 1]]
print(f"from peak to peak: {(peaks[-1] - peaks[0]) * step / (len(peaks) - 1):.1f} hours")
for hour in range(0, 25, 3):
    print(f"{hour:2d} h", "#" * round(20 * tail[peaks[0] + int(hour / step)]))
```

<pre class="gl-out" markdown="0"><code>from peak to peak: 24.0 hours
 0 h ##############################################################
 3 h ###########################
 6 h ###########
 9 h ####
12 h ##
15 h #####
18 h #######################################
21 h ########################################################
24 h ##############################################################</code></pre>

In this model a turn takes 24 hours. The delay and the speed at which the protein decays were chosen to make it so. In a real cell dozens of proteins take part.

## Why light is needed

In people the inner day lasts on average 24 hours and 11 minutes. This was measured in 1999, when people lived for weeks in dim light without clocks. So everyone has to correct their clock a little each day, and light does it best of all.

In the eye there are special cells for this. They don’t draw a picture but measure how bright it is around. Some blind people have lost all the cells of sight and kept these, and their clocks still follow the sun.

Light in the morning moves the clock forward, and light late in the evening moves it back. This is why bright light late in the evening makes it harder to fall asleep. After a flight across several time zones the clock shifts by about an hour a day, so it takes about a week to get used to a difference of seven hours.
