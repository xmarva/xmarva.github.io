---
layout: term
permalink: /glossary/bayesian-brain/
term: bayesian-brain
title: "Bayesian brain"
aka: "Bayesian brain hypothesis, perception as inference"
seo_title: "Bayesian brain, why we see what we expect"
seo_description: "The Bayesian brain is the idea that perception joins what the senses say with what we expected. How the two are weighed, what experiments show, Python code."
answer: "The Bayesian brain is the idea that we see the world by joining two things, what the senses report and what we expected to see. If the picture is clear, we trust our eyes. If it is dark or misty, expectation takes over, and then it is easy to take a coat on a chair for a person. The idea is named after Thomas Bayes, an 18th-century mathematician whose rule shows how to join the two correctly. In many experiments people behave close to this rule, though not in all."
draw:
  label: "How much the eyes are trusted in different light. In daylight 94 percent, at dusk 50, in the dark 10."
  rows:
    - { name: "daylight", width: 94, text: "94%" }
    - { name: "dusk", width: 50, text: "50%" }
    - { name: "dark", width: 10, text: "10%", rest: true }
  note: "How much one should rely on the eyes by Bayes’ rule when judging the height of a step. The rest is what one knows about steps in general. The numbers are from the program below."
lessons:
  - url: /blog/2026/cognitive-science-03-bayesian-brain/
    why: "Seven experiments and illusions explained by one rule"
sources:
  - "Ernst, M. O., & Banks, M. S. (2002). [Humans integrate visual and haptic information in a statistically optimal fashion](https://doi.org/10.1038/415429a). Nature, 415, 429–433."
  - "Weiss, Y., Simoncelli, E. P., & Adelson, E. H. (2002). [Motion illusions as optimal percepts](https://doi.org/10.1038/nn858). Nature Neuroscience, 5(6), 598–604."
  - "Xiang, Y., Graeber, T., Enke, B., & Gershman, S. J. (2021). [Confidence and central tendency in perceptual judgment](https://doi.org/10.3758/s13414-021-02300-6). Attention, Perception, & Psychophysics, 83(7), 3024–3034."
near: [prior, predictive-coding, free-energy-principle, surprisal]
og_image: https://modelsofmind.com/assets/img/glossary/card-bayesian-brain.png
og_image_alt: "Bayesian brain, why we see what we expect"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## A step in the dark

You are walking up a staircase. Steps are usually about 17 centimetres high, and your feet know this. This time one of them is unusual, and the eyes say 23. Whom should you believe?

It depends on the light. In daylight the eyes are hardly ever mistaken. In the dark they may be out by several centimetres, and then it is wiser to rely on experience. Bayes’ rule gives the best way to join the two.

$$\text{seen} = w \cdot \text{eyes} + (1 - w) \cdot \text{expected}$$

Here $$w$$ is the trust in the eyes, from 0 to 1. The less the eyes err compared with how much steps differ from each other, the larger it is.

```python
import numpy as np

heights = np.arange(5, 40, 0.1)                                  # possible heights of a step, in centimetres
bell = lambda middle, width: np.exp(-(heights - middle) ** 2 / (2 * width ** 2))
usual = bell(17, 2)                                              # what steps are usually like

print("light     eyes say  seen as  trust in eyes")
for light, blur in (("daylight", 0.5), ("dusk", 2), ("dark", 6)):
    belief = usual * bell(23, blur)                              # expectation times what the eyes say
    seen = (heights * belief).sum() / belief.sum()
    print(f"{light:8}  {23:8}  {seen:7.1f}  {(seen - 17) / (23 - 17):13.0%}")
```

<pre class="gl-out" markdown="0"><code>light     eyes say  seen as  trust in eyes
daylight        23     22.6            94%
dusk            23     20.0            50%
dark            23     17.6            10%</code></pre>

In daylight the step looks 22.6 centimetres high, almost what the eyes say. At dusk it is 20, exactly in the middle. In the dark it is 17.6, almost an ordinary step, and a person will probably stumble.

## What is seen in people

**A quick look.** In one experiment 300 people were shown dots on a screen, told how many there usually were, and asked how many there were now. When the dots were shown for a tenth of a second, the answers were pulled towards the usual number much more strongly than after two seconds. This was so for 93% of the people whose answers could be described by the rule.

**A faint picture.** Things that hardly stand out from the background seem to move more slowly than clear ones. One explanation is that most things around us stand still or move slowly, and when the picture is poor, the brain leans towards the slow.

**Sight and touch.** In 2002 Marc Ernst and Martin Banks let people judge the height of a block by eye and with their fingers at the same time. When the picture was spoiled with noise, people began to trust their fingers more, and by almost exactly as much as the rule requires.

## Illusions as right answers

In the 1860s Hermann von Helmholtz wrote that we see what would usually have caused such signals. An illusion appears when the usual cause isn’t there. Press gently on the outer corner of a closed eye, and a spot of light will appear near the nose. Usually such a signal comes from light on the side of the nose, and the brain gives its usual answer.

## What is argued about

- The brain may behave as if it were using Bayes’ rule without calculating any probabilities. A ball flies along a parabola and doesn’t solve equations.
- By choosing a suitable expectation one can explain almost any result afterwards. So the strongest experiments are those where the expectation was measured or set in advance.
- People don’t always follow the rule. In the experiment with dots their answers varied more than it predicts.

What we expect before looking is called a [prior](/glossary/prior/). The page about [predictive coding](/glossary/predictive-coding/) describes how the brain could do this by comparing forecasts with signals.
