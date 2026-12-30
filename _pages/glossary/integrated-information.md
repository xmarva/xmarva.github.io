---
layout: term
permalink: /glossary/integrated-information/
term: integrated-information
title: "Integrated information theory"
aka: "IIT, Φ, phi, integrated information"
seo_title: "Integrated information theory, consciousness and phi"
seo_description: "Integrated information theory says a system is conscious as far as its parts act as one whole. What Φ measures, a small example in Python, and the dispute."
answer: "Integrated information theory links consciousness with how strongly the parts of a system act as a whole. If a system can be cut into two halves and nothing changes, it has no consciousness of its own. If any cut destroys something, there is consciousness, and the more is lost, the more of it there is. This amount is denoted by the Greek letter Φ, “phi”. The theory was proposed by the neuroscientist Giulio Tononi in 2004. It has loyal supporters and equally determined opponents, because some of its conclusions are very strange."
draw:
  label: "How many signals are lost at the weakest cut in three systems of three lamps. In a chain 0, in a ring 1, if all are linked with all 2."
  rows:
    - { name: "a chain", width: 3, text: "0", rest: true }
    - { name: "a ring", width: 50, text: "1" }
    - { name: "all with all", width: 100, text: "2" }
  note: "Three lamps send signals to one another. How many signals are lost if the system is cut at its weakest place. This is a simplified calculation, the real Φ is worked out in a much more complicated way."
lessons:
  - url: /blog/2026/theories-of-consciousness/
    why: "The predictions of the theory, how they were tested, and the letter of 124 scientists"
sources:
  - "Tononi, G. (2004). [An information integration theory of consciousness](https://doi.org/10.1186/1471-2202-5-42). BMC Neuroscience, 5, 42."
  - "Albantakis, L., Barbosa, L., Findlay, G., et al. (2023). [Integrated information theory (IIT) 4.0](https://doi.org/10.1371/journal.pcbi.1011465). PLoS Computational Biology, 19(10), e1011465."
  - "Aaronson, S. (2014). [Why I am not an integrated information theorist](https://scottaaronson.blog/?p=1799). Shtetl-Optimized."
  - "Tononi, G., & Koch, C. (2015). [Consciousness: here, there and everywhere?](https://doi.org/10.1098/rstb.2014.0167) Philosophical Transactions of the Royal Society B, 370, 20140167."
  - "Cogitate Consortium. (2025). [Adversarial testing of global neuronal workspace and integrated information theories of consciousness](https://doi.org/10.1038/s41586-025-08888-1). Nature, 642, 133–142."
near: [global-workspace, covert-consciousness, panpsychism, functionalism]
og_image: https://modelsofmind.com/assets/img/glossary/card-integrated-information.png
og_image_alt: "Integrated information theory, consciousness and phi"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Why a camera doesn’t see

A camera has millions of light-sensitive points. Together they record a picture with more detail than you can remember. But each point works by itself. Saw the sensor in half, and each half will go on recording its part as if nothing had happened.

With you it is different. You don’t see the left half of a room and the right half separately, you see one room. According to Tononi, this unity is one of the main properties of consciousness, and it has to be looked for in how the parts are linked.

## A simplified calculation

Take three lamps A, B and C, which send signals to one another. We divide them into two groups in every possible way and each time stop the signals going from one group to the other. Then we look for the cut at which the least is lost.

```python
from itertools import combinations

systems = {                                                  # who sends one yes-or-no signal to whom
    "three separate lamps": [],
    "a chain": [("A", "B"), ("B", "C")],
    "a pair and a third": [("A", "B"), ("B", "A")],
    "a ring": [("A", "B"), ("B", "C"), ("C", "A")],
    "all with all": [("A", "B"), ("B", "A"), ("B", "C"), ("C", "B"), ("A", "C"), ("C", "A")],
}

def weakest_cut(links):                                      # stop the signals going from one group to the rest, lose the least
    groups = [set(g) for size in (1, 2) for g in combinations("ABC", size)]
    return min(sum(a in group and b not in group for a, b in links) for group in groups)

print("system                signals  lost at the weakest cut")
for name, links in systems.items():
    print(f"{name:21} {len(links):7}  {weakest_cut(links)}")
```

<pre class="gl-out" markdown="0"><code>system                signals  lost at the weakest cut
three separate lamps        0  0
a chain                     2  0
a pair and a third          2  0
a ring                      3  1
all with all                6  2</code></pre>

Each line shows a system, the number of signals in it (*signals*) and how many of them are lost at the weakest cut (*lost at the weakest cut*).

In a chain A passes a signal to B and B to C. There are two signals, but nothing returns to A. If the signals from B and C *to* A are forbidden, nothing changes, so the loss is 0. In a ring each lamp influences the others in the end, and any cut breaks something. If all are linked with all, the loss is even bigger. Three separate lamps, and a pair with a third lamp that isn’t linked to it, can be divided without any loss, so they get 0 too.

The real Φ is calculated differently and in a much more complicated way, through the probabilities of all the states of the system. But the idea is the same, Φ shows how much is lost at the weakest cut.

## What follows from the theory

- **It matters how a thing is built.** What it does isn’t enough. Two devices may behave in the same way, while Φ is large in one and zero in the other.
- **Signals must come back.** In a network where they go only forward, Φ is zero, however clever its answers are.
- **An ordinary computer has almost no consciousness**, even if it imitates a human brain exactly. A program may be complicated, but the links between the parts of a processor are simple. This is the opposite of [functionalism](/glossary/functionalism/), the view that only the work done matters, whoever or whatever does it.

## What it is criticised for

In 2014 the computer scientist Scott Aaronson showed that by the formula a large but simple grid of identical parts can have more Φ than a human brain. It would do nothing clever. Tononi agreed with the calculation and replied that such a grid would indeed be conscious. For many this was a reason to give up the theory.

The second difficulty is practical. For a brain Φ can’t be calculated, there are too many ways of cutting it.

In 2025 a large test showed a mixed result. What a person sees could be read from the back part of the brain, as the theory says. But the steady joint work of its areas, which the theory also predicts, wasn’t found. Back in 2023, soon after the first results of this test were announced, 124 researchers signed a letter in which they called the theory pseudoscience. Others considered this too harsh.

The theory has been useful too. It suggested a test in which a magnetic pulse is sent into the brain and the brain’s response is recorded. It helps to find signs of consciousness in patients who don’t respond. More on this on the page about [covert consciousness](/glossary/covert-consciousness/).
