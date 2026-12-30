---
layout: term
permalink: /glossary/brain-computer-interface/
term: brain-computer-interface
title: "Brain-computer interface"
aka: "BCI, neural interface"
seo_title: "Brain-computer interface, how thoughts move a cursor"
seo_description: "A brain-computer interface turns the signals of nerve cells into movements of a cursor or into words. How a decoder learns and what patients can already do."
answer: "A brain-computer interface is a device that records the signals of the brain and turns them into commands for a computer, a robotic arm or a voice. It is made first of all for people whose brain works but whose body doesn’t obey. The translation is done by a program that has learned on this person’s signals."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "What the language areas of the brain and a language model have in common"
sources:
  - "Hochberg, L. R., Serruya, M. D., Friehs, G. M., et al. (2006). [Neuronal ensemble control of prosthetic devices by a human with tetraplegia](https://doi.org/10.1038/nature04970). Nature, 442(7099), 164–171."
  - "Hochberg, L. R., Bacher, D., Jarosiewicz, B., et al. (2012). [Reach and grasp by people with tetraplegia using a neurally controlled robotic arm](https://doi.org/10.1038/nature11076). Nature, 485(7398), 372–375."
  - "Willett, F. R., Kunz, E. M., Fan, C., et al. (2023). [A high-performance speech neuroprosthesis](https://doi.org/10.1038/s41586-023-06377-x). Nature, 620(7976), 1031–1036."
  - "Card, N. S., Wairagkar, M., Iacobacci, C., et al. (2024). [An Accurate and Rapidly Calibrating Speech Neuroprosthesis](https://doi.org/10.1056/NEJMoa2314132). New England Journal of Medicine, 391(7), 609–618."
  - "Kunz, E. M., Abramovich Krasa, B., Kamdar, F., et al. (2025). [Inner speech in motor cortex and implications for speech neuroprostheses](https://doi.org/10.1016/j.cell.2025.06.015). Cell, 188(17), 4658–4673."
  - "MIT Technology Review (2026). [Brain-computer interface trials are taking off](https://www.technologyreview.com/2026/06/19/1139270/)."
near: [motor-cortex, eeg, population-coding, linear-regression]
og_image: https://modelsofmind.com/assets/img/glossary/card-brain-computer-interface.png
og_image_alt: "Brain-computer interface, how thoughts move a cursor"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/brain-computer-interface.liquid %}

## The road from a wish to a movement

When you want to move a hand, cells of the [motor cortex](/glossary/motor-cortex/) give signals, and these run down the spinal cord to the muscles. If the spinal cord is damaged, the signals have nowhere to go. But they are still there. A person who was paralysed years ago imagines a movement, and the cells answer almost as before.

So electrodes are placed on the cortex or in it. The best known array of electrodes is a square of four by four millimetres with 96 needles. Every needle hears one or several cells. The signals go to a computer, and it guesses what movement the person wants.

## How a program learns to understand cells

First comes a lesson. A cursor moves on the screen, and the person imagines leading it. The program looks at which cells become busier with which movement. One prefers movement to the right, another up, and each makes mistakes. Together they give a good answer, and this is called a [population code](/glossary/population-coding/).

In the simplest case the program multiplies the signal of each cell by a weight it has learned and adds everything up. This is an ordinary [linear regression](/glossary/linear-regression/).

```python
import numpy as np

rng = np.random.default_rng(0)
cells = rng.normal(size=(96, 2))                                # how each of 96 cells reacts to a wish to go right and up

def activity(wish):
    return cells @ wish + rng.normal(size=96)                   # every cell is noisy

# lesson: the person imagines movements that are shown on the screen, and the program looks at the cells
wishes = rng.normal(size=(300, 2))
seen = np.array([activity(w) for w in wishes])
decoder = np.linalg.lstsq(seen, wishes, rcond=None)[0]          # ordinary linear regression

for name, wish in (("right", (1, 0)), ("up", (0, 1)), ("left and down", (-1, -1))):
    x, y = activity(np.array(wish)) @ decoder
    print(f"wants to go {name:14s} {wish}   the cursor goes ({x:.1f}, {y:.1f})")
```

<pre class="gl-out" markdown="0"><code>wants to go right          (1, 0)   the cursor goes (1.0, -0.2)
wants to go up             (0, 1)   the cursor goes (0.0, 0.8)
wants to go left and down  (-1, -1)   the cursor goes (-1.0, -0.8)</code></pre>

The program was never told what each of the 96 cells means. It worked it out from three hundred examples, and now it moves the cursor nearly where the person wants.

## What patients can already do

In 2006 a paralysed man moved a cursor in this way, opened e-mail on a training screen and switched on a television. In 2012 a woman who had been paralysed for many years picked up a bottle with a robotic arm and drank coffee from it by herself.

Then came speech. A person with ALS, a disease in which the muscles gradually stop obeying, tries to say a phrase. The lips hardly move, but the cortex sends commands to them. In 2023 such commands were turned into text at 62 words a minute, and about one word in four was wrong. In 2024, for another patient, 97.5% of the words were correct, with a vocabulary of 125,000. A computer spoke them in a voice like his own before the illness.

A language model takes part here as well. The cells say roughly which sounds were meant, and the model chooses the words that make a likely phrase of them.

## Does it read thoughts?

These devices listen to the areas that control the hand or the mouth. They mainly catch an attempt to move or to say something. But in 2025 a trace of inner speech, the words that a person says silently to themselves, was found in the same areas. So researchers propose safeguards, such as a code phrase without which the program doesn’t decode such speech.

There are also caps with electrodes that are worn without an operation. They use an [EEG](/glossary/eeg/), and it is far less exact. With them one can choose a letter or a direction, but slowly.

Implants have their own difficulties. An operation on the brain is needed, the tissue around the needles changes with time, and the program has to be taught again. By an estimate made in the summer of 2026, there are only about 150 people in the world with such electrodes.
