---
layout: term
permalink: /glossary/free-energy-principle/
term: free-energy-principle
title: "Free energy principle"
aka: "FEP, Karl Friston’s principle"
seo_title: "Free energy principle, Friston’s idea in plain words"
seo_description: "The free energy principle says that living things avoid surprises. What free energy is, how it is linked with Bayes’ rule, a small sum and the criticism."
answer: "The free energy principle is Karl Friston’s idea that everything living tries to stay in states that are usual for it. A fish stays in water, and a person keeps a temperature of about 37 degrees. To do this one must avoid surprises, but a creature can’t work out directly how surprising its situation is. According to Friston it reduces another quantity, free energy, which can be calculated and is never smaller than the surprise. This is a term from statistics, linked with energy in physics only by a similar formula."
draw:
  label: "Free energy for four beliefs about rain. With a belief of 5 percent it is 1.74, with 30 percent 1.16, with 66 percent 0.89, the smallest, and with 95 percent 1.14."
  rows:
    - { name: "belief 5%", width: 100, text: "1.74", rest: true }
    - { name: "belief 30%", width: 67, text: "1.16", rest: true }
    - { name: "belief 66%", width: 51, text: "0.89" }
    - { name: "belief 95%", width: 66, text: "1.14", rest: true }
  note: "You see a wet street and wonder whether it has rained. The bars show the free energy for different degrees of belief in rain. It is smallest at 66%, and this is also the right answer by Bayes’ rule."
lessons:
  - url: /blog/2026/free-energy-principle/
    why: "The whole principle with formulas, experiments and objections"
sources:
  - "Friston, K. (2010). [The free-energy principle: a unified brain theory?](https://doi.org/10.1038/nrn2787) Nature Reviews Neuroscience, 11, 127–138."
  - "Isomura, T., Kotani, K., Jimbo, Y., & Friston, K. J. (2023). [Experimental validation of the free-energy principle with in vitro neural networks](https://doi.org/10.1038/s41467-023-40141-z). Nature Communications, 14, 4547."
  - "Aguilera, M., Millidge, B., Tschantz, A., & Buckley, C. L. (2022). [How particular is the physics of the free energy principle?](https://doi.org/10.1016/j.plrev.2021.11.001) Physics of Life Reviews, 40, 24–50."
near: [surprisal, active-inference, markov-blanket, predictive-coding]
og_image: https://modelsofmind.com/assets/img/glossary/card-free-energy-principle.png
og_image_alt: "Free energy principle, Friston’s idea in plain words"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Three ways to be surprised less

Suppose you have come into a room and it is colder than you expected. The difference between what you expected and what you feel can be removed in three ways.

1. **Change your mind.** The window must be open. This is perception.
2. **Remember for the future.** It is always cold in this room. This is learning.
3. **Change the world.** Get up and close the window. This is action, and Friston calls it [active inference](/glossary/active-inference/).

Usually these three things are studied separately. The principle describes them all as one, as making free energy smaller.

## What free energy is

You look out and see a wet street. Has it rained? You have a belief, say 30% for rain. How good is it?

$$F = S + D$$

$$S$$ is the [surprisal](/glossary/surprisal/) of the wet street, a number that shows how rare such a sight is for you. $$D$$ is how far your belief is from the best possible one, which would be given by Bayes’ rule. It is never less than zero. $$F$$ is the free energy.

In life there are too many possible causes of what you see, and $$S$$ and $$D$$ can’t be worked out separately. But their sum can be calculated from what you know, how often it rains and how often the street is wet with rain and without it. The program below does this. It has only two causes, rain or something else, so as a check it can work out $$S$$ too.

```python
import numpy as np

rain = 0.3                                                # it rains on 30% of the days
wet_if_rain, wet_if_dry = 0.9, 0.2                        # how often the street is wet with rain and without it
joint = np.array([rain * wet_if_rain, (1 - rain) * wet_if_dry])     # wet and rain, wet and no rain
surprise = -np.log(joint.sum())                           # how unexpected a wet street is

print("belief in rain  free energy")
for q in (0.05, 0.30, 0.50, 0.66, 0.80, 0.95):
    belief = np.array([q, 1 - q])
    free = (belief * (np.log(belief) - np.log(joint))).sum()
    print(f"{q:14.0%}  {free:11.3f}")
print(f"surprise of a wet street {surprise:.3f}")
print(f"exact belief by Bayes’ rule {joint[0] / joint.sum():.0%}")
```

<pre class="gl-out" markdown="0"><code>belief in rain  free energy
            5%        1.735
           30%        1.158
           50%        0.945
           66%        0.892
           80%        0.940
           95%        1.144
surprise of a wet street 0.892
exact belief by Bayes’ rule 66%</code></pre>

It rains on 30% of the days. With a belief of 5% the free energy is large, and at 66% it is smallest and equal to the surprise itself, 0.892. The program uses the natural logarithm, in bits it would be 1.29. Bayes’ rule gives the same 66%. So one can come to the right conclusion simply by changing the belief until the number stops getting smaller.

One kind of neural network, the variational autoencoder, which learns to compress pictures and make new ones, is trained in the same way. The same number is taken there with the opposite sign and called ELBO.

## A dark room

If living things avoid surprises, why don’t we all sit in a dark, quiet room, where nothing happens? Friston answers that surprise depends on what one expects. A person expects food, conversation and light, so a day in a dark room will be a very surprising one.

## What has been tested

In 2023 Takuya Isomura, Friston and their colleagues grew nerve cells of a rat in a dish and sent them signals. A model based on the principle, set up from the first 10 sessions, predicted how the links between the cells would change over the next 90, with an error below 4%. This is a serious result, though it is about cells in a dish and a single task.

## What it is criticised for

- **It can’t be refuted.** Friston says so himself. In his view it is a general principle, like some principles of physics, and only particular theories built on it can be tested, such as [predictive coding](/glossary/predictive-coding/).
- **It explains too much.** If any behaviour fits the principle, it says little about why the behaviour is as it is.
- **The mathematics doesn’t always work.** In 2022 Miguel Aguilera and his colleagues checked the derivation on simple systems and found that the conditions it needs are met only rarely.
