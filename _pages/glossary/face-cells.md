---
layout: term
permalink: /glossary/face-cells/
term: face-cells
title: "Face cells"
aka: "Face-selective neurons, face patches, fusiform face area"
seo_title: "Face cells, neurons that respond to faces"
seo_description: "Face cells are nerve cells that respond to faces much more strongly than to other things. How they were found, what happens without them, and a check in code."
answer: "Face cells are nerve cells that respond to faces much more strongly than to houses, hands or cups. In monkeys and in people they are gathered in several small areas of the brain, and one of them in people is called the fusiform face area. If it is damaged, a person may stop recognising even close relatives by their faces, though they see everything else well and recognise people by voice. Something similar can be found in neural networks that were never specially taught to recognise faces."
draw:
  label: "Share of digits recognised by a small network. The digit 4 falls from 92 percent to 70 without its twenty units, the digit 0 stays at 97."
  rows:
    - { name: "4 before", width: 92, text: "92%", rest: true }
    - { name: "4 after", width: 70, text: "70%" }
    - { name: "0 before", width: 97, text: "97%", rest: true }
    - { name: "0 after", width: 97, text: "97%" }
  note: "A small network recognises handwritten digits. The bars show how well it recognises the digits 4 and 0 before and after the twenty units that answered most strongly to the digit 4 were switched off."
lessons:
  - url: /blog/2026/cognitive-science-04-ventral-stream/
    why: "Units for faces in a network trained on photos, and what happens when they are switched off"
sources:
  - "Kanwisher, N., McDermott, J., & Chun, M. M. (1997). [The fusiform face area: a module in human extrastriate cortex specialized for face perception](https://doi.org/10.1523/JNEUROSCI.17-11-04302.1997). The Journal of Neuroscience, 17(11), 4302–4311."
  - "Parvizi, J., Jacques, C., Foster, B. L., et al. (2012). [Electrical stimulation of human fusiform face-selective regions distorts face perception](https://doi.org/10.1523/JNEUROSCI.2609-12.2012). The Journal of Neuroscience, 32(43), 14915–14920."
  - "Chang, L., & Tsao, D. Y. (2017). [The code for facial identity in the primate brain](https://doi.org/10.1016/j.cell.2017.05.011). Cell, 169(6), 1013–1028."
near: [ventral-stream, receptive-field, fmri, ablation]
og_image: https://modelsofmind.com/assets/img/glossary/card-face-cells.png
og_image_alt: "Face cells, neurons that respond to faces"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How they were found

Around 1970 Charles Gross and colleagues recorded cells at the far end of the visual path in monkeys and came across some that answered to a hand or a face. Few believed them, because it was thought that single cells were only able to answer to lines and spots.

In 1997 Nancy Kanwisher and colleagues found by [fMRI](/glossary/fmri/) a place in the human brain that answered to faces more strongly than to objects, houses or hands. Doris Tsao and colleagues found such places in monkeys too, and in 2006 lowered a thin electrode into one of them. Of the cells that answered to pictures at all, 97% preferred faces.

## Whether they are needed for recognising faces

That a cell answers to a face doesn’t yet mean that recognition depends on it. That it does depend on them is shown by cases when such areas work badly.

- After damage to them some people develop prosopagnosia, the inability to recognise faces. They see that this is a face with eyes and a nose, but can’t say whose. It also happens from birth.
- In 2012 Josef Parvizi and colleagues passed a weak current through this area in a patient who had electrodes in the brain before an operation. The doctor’s face changed before the patient’s eyes, “you just turned into somebody else”, while everything around stayed the same.

## The same check on a neural network

In a network one can switch off any units and look at what it has forgotten. Our small network recognises handwritten digits. For the digit 4 we find the 20 units of 200 that answer to it more than to the others and make them silent. Then we do the same for the digit 6.

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.neural_network import MLPClassifier

x, y = load_digits(return_X_y=True); x = x / 16
net = MLPClassifier((200,), max_iter=300, random_state=0).fit(x[:1200], y[:1200])
new, answer = x[1200:], y[1200:]
hidden = lambda pictures: np.maximum(0, pictures @ net.coefs_[0] + net.intercepts_[0])
cells = hidden(x[:1200])

def right(silent=()):                                         # share of right answers for each digit
    h = hidden(new); h[:, list(silent)] = 0                   # the silent cells give out nothing
    guess = (h @ net.coefs_[1] + net.intercepts_[1]).argmax(1)
    return [np.mean(guess[answer == d] == d) for d in range(10)]

def lovers(digit, count=20):                                  # cells that answer to one digit more than to the rest
    own, rest = cells[y[:1200] == digit], cells[y[:1200] != digit]
    return np.argsort((own.mean(0) - rest.mean(0)) / (cells.std(0) + 1e-9))[-count:]

print("digit              " + "".join(f"{d:6}" for d in range(10)))
print("the whole network  " + "".join(f"{v:6.0%}" for v in right()))
print("without cells of 4 " + "".join(f"{v:6.0%}" for v in right(lovers(4))))
print("without cells of 6 " + "".join(f"{v:6.0%}" for v in right(lovers(6))))
chance = np.mean([right(np.random.default_rng(s).choice(200, 20, False)) for s in range(20)], 0)
print("without any 20     " + "".join(f"{v:6.0%}" for v in chance))
```

<pre class="gl-out gl-told" markdown="0"><code>digit                   0     1     2     3     4     5     6     7     8     9
the whole network     97%   87%  100%   81%   92%   98%   98%   95%   91%   93%
without cells of 4    97%   84%  100%   89%   70%   98%   98%   89%   87%   91%
without cells of 6    98%   84%  100%   82%   93%  100%   79%   95%   69%   95%
without any 20        96%   85%   99%   82%   91%   98%   98%   95%   90%   90%</code></pre>

Without the units for the digit 4 (*without cells of 4*) the network recognises 70% of fours instead of 92%. Most of the other digits have hardly suffered. Without the units for the digit 6 the share of recognised sixes falls from 98% to 79%, but the eights suffer too, from 91% to 69%, because these digits look alike and share some units. If 20 random units are switched off (*without any 20*, the average of twenty tries), almost nothing changes.

In our lesson we did the same with a large network that recognises photos. Among the thousand kinds of things it was taught there are no faces, yet it had units that answered to them. But it could hardly tell one face from another even before they were switched off, with 16% of right answers against 12.5% by guessing, so for faces the check showed little. With cars it was clearer. Without the units that answer to cars the network recognised them in 44% of cases instead of 59%, and other things almost as before.

## Is there a separate cell for each person

There is an old joke about a “grandmother cell”, one that answers only to your grandmother. In 2005 Rodrigo Quian Quiroga and colleagues found something similar in patients, a cell that answered to photos of the actress Jennifer Aniston and hardly to anyone else.

But it isn’t one cell that recognises a person. If each face had only one cell, then after the death of that cell we would stop recognising the person. More likely a face is coded by many cells at once, and each measures some feature, for example the distance between the eyes. In 2017 Le Chang and Doris Tsao recorded about 200 such cells in monkeys and by their activity could draw the face that the monkey was looking at.

## What is still argued about

Some scientists believe that this area is meant for faces from birth. Others think that it serves anything we know in detail, and faces are simply what everyone has most practice with. There are experiments in support of both.
