---
layout: term
permalink: /glossary/synesthesia/
term: synesthesia
title: "Synesthesia"
aka: "Synaesthesia"
seo_title: "Synesthesia, why some people see letters in colour"
seo_description: "In synesthesia one sense wakes another, so a letter has a colour or a sound has a taste. How it is told from imagination, how common it is and how it arises."
answer: "Synesthesia is a feature of perception in which one sensation automatically brings another with it. A person may see each letter in its own colour, feel the taste of words or see sounds. It isn’t an illness, and about four people in a hundred have it."
lessons:
  - url: /blog/2026/cognitive-science-05-attention-binding/
    why: "How the brain joins colour, shape and place into one object"
sources:
  - "Simner, J., Mulvenna, C., Sagiv, N., et al. (2006). [Synaesthesia: the prevalence of atypical cross-modal experiences](https://doi.org/10.1068/p5469). Perception, 35(8), 1024–1033."
  - "Eagleman, D. M., Kagan, A. D., Nelson, S. S., et al. (2007). [A standardized test battery for the study of synesthesia](https://doi.org/10.1016/j.jneumeth.2006.07.012). Journal of Neuroscience Methods, 159(1), 139–145."
  - "Nunn, J. A., Gregory, L. J., Brammer, M., et al. (2002). [Functional magnetic resonance imaging of synesthesia: activation of V4/V8 by spoken words](https://doi.org/10.1038/nn818). Nature Neuroscience, 5(4), 371–375."
  - "Witthoft, N., & Winawer, J. (2013). [Learning, memory, and synesthesia](https://doi.org/10.1177/0956797612452573). Psychological Science, 24(3), 258–265."
  - "Witthoft, N., Winawer, J., & Eagleman, D. M. (2015). [Prevalence of learned grapheme-color pairings in a large online sample of synesthetes](https://doi.org/10.1371/journal.pone.0118996). PloS One, 10(3), e0118996."
near: [visual-cortex, qualia, binding-problem, inverted-spectrum]
og_image: https://modelsofmind.com/assets/img/glossary/card-synesthesia.png
og_image_alt: "Synesthesia, why some people see letters in colour"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/synesthesia.liquid %}

## A letter that has a colour

For many people with synesthesia the letter A is always, say, red. They know perfectly well that it is printed in black. The redness is simply there, just as the word “lemon” has a meaning for you that you can’t switch off.

The colours are different in different people, and they argue about whose A is “right”. The writer Vladimir Nabokov devoted several pages of his memoirs to the colours of his letters. His mother had them too, and only some of the shades were the same.

There are all sorts of combinations. The days of the week have colours, and this is the commonest kind. Numbers stand in space along a line. Music appears as moving shapes. In a rare kind words have a taste.

## How to check it from outside

Nobody can look into another person’s perception. But it can be tested. A person is asked to choose a colour for every letter, and some time later they are asked again without warning.

```python
import random

random.seed(4)
letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

def chooses(own, slip):
    """The colour of a letter on a wheel of 360 degrees, with a small slip each time."""
    return {k: v + random.gauss(0, slip) for k, v in own.items()}

def difference(a, b):
    return sum(abs((a[k] - b[k] + 180) % 360 - 180) for k in letters) / len(letters)

own = {k: random.uniform(0, 360) for k in letters}
synesthete = [chooses(own, 6) for _ in range(2)]                # the letter really has a colour
others = [{k: random.uniform(0, 360) for k in letters} for _ in range(2)]   # each time a new guess
print(f"synesthete: between two tests the colour moved by {difference(*synesthete):.0f} degrees")
print(f"others:     between two tests the colour moved by {difference(*others):.0f} degrees")
```

<pre class="gl-out" markdown="0"><code>synesthete: between two tests the colour moved by 6 degrees
others:     between two tests the colour moved by 104 degrees</code></pre>

In this model the colour is a place on a wheel of 360 degrees. For a person with synesthesia it shifts only slightly. The others can’t remember 26 random choices, and the second time the colours are quite different. Real tests are made in the same way, and those who only have a rich imagination don’t pass them.

In 2006 Julia Simner and her colleagues tested five hundred people who hadn’t been specially selected. Synesthesia turned out to be 88 times more common than had been thought. Women and men had it about equally often.

## What happens in the brain

In 2002 people who see colours when they hear words were put into a scanner. When they listened to speech, the area of the [visual cortex](/glossary/visual-cortex/) that works with colour became active, though there was nothing coloured in front of them. It is as if a signal from one area also went to the neighbouring one.

Why this happens is not settled. Perhaps extra links between areas remain from childhood, when there are many more of them. Perhaps the links are ordinary, but in most people they are held back.

## Letters from a fridge door

Synesthesia runs in families, so heredity plays a part. But the particular colours may be learned. Nathan Witthoft and Jonathan Winawer found eleven people whose colours matched a set of magnetic letters they had had as children. Later the colours of 6,588 people were looked through, and in at least 6% of them the same set could be recognised.

So the tendency seems to be inborn, while what exactly is joined with what may depend on a toy. In this respect synesthesia resembles an ordinary memory, only it comes by itself and never fades.
