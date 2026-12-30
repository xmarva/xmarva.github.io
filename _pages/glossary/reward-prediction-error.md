---
layout: term
permalink: /glossary/reward-prediction-error/
term: reward-prediction-error
title: "Reward prediction error"
aka: "RPE, temporal difference error, dopamine signal"
seo_title: "Reward prediction error, what dopamine tells the brain"
seo_description: "Reward prediction error is the difference between the reward that came and the one that was expected. How dopamine cells show it and how AI uses it, with code."
answer: "Reward prediction error is the difference between the reward that came and the one that was expected. If something turned out better than expected, the error is above zero, if it came out as expected, it is zero, and if worse, below zero. From this difference both animals and computer programs learn what leads to good things. In the brain it is signalled by some of the cells that release dopamine. So a pleasant thing that is fully expected hardly excites these cells."
draw:
  label: "The signal of a dopamine cell at the moment of the juice. An unexpected juice plus 1, an expected one 0, a promised juice that didn’t come minus 1."
  cells:
    - { name: "juice nobody expected", cells: ["++1.0"] }
    - { name: "expected juice", cells: ["+0.0"] }
    - { name: "promised juice didn’t come", cells: ["-−1.0"] }
  note: "The prediction error at the moment when juice was given or should have been given. The numbers are from the program below."
lessons:
  - url: /blog/2026/brain-and-ai-models/
    why: "What dopamine cells and the learning of computer programs have in common"
sources:
  - "Schultz, W., Dayan, P., & Montague, P. R. (1997). [A neural substrate of prediction and reward](https://doi.org/10.1126/science.275.5306.1593). Science, 275, 1593–1599."
  - "Dabney, W., Kurth-Nelson, Z., Uchida, N., et al. (2020). [A distributional code for value in dopamine-based reinforcement learning](https://doi.org/10.1038/s41586-019-1924-6). Nature, 577, 671–675."
  - "Jeong, H., Taylor, A., Floeder, J. R., et al. (2022). [Mesolimbic dopamine release conveys causal associations](https://doi.org/10.1126/science.abq6740). Science, 378(6626)."
near: [ppo, reward-model, hebbian-learning, grid-cells]
og_image: https://modelsofmind.com/assets/img/glossary/card-reward-prediction-error.png
og_image_alt: "Reward prediction error, what dopamine tells the brain"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## An experiment with juice

In the 1990s Wolfram Schultz recorded single cells in the brains of monkeys, those that release dopamine, a substance that nerve cells use to pass signals to each other. A monkey sat quietly, and from time to time it was given a drop of juice.

- At first the juice came without warning, and the cells answered with a burst of activity.
- Then before the juice a light began to go on. After many repeats the cells answered to the light, and to the juice no longer.
- Sometimes the light went on and no juice came. Just at the moment when it should have come the cells fell silent.

If dopamine meant pleasure, the juice would always cause a burst. In 1997 Schultz, Peter Dayan and Read Montague noticed that the cells behave like a quantity well known from the theory of learning machines, the prediction error.

## The formula

$$\delta = r + V_2 - V_1$$

Here $$r$$ is the reward that has just come, $$V_1$$ is how much reward was expected a moment ago, $$V_2$$ is how much is expected from this moment on, and $$\delta$$ is the error. It isn’t zero in two cases, when the reward itself is a surprise and when news has come that changes the expectation.

After each error the expectation is moved a little towards what happened. This way of learning is called temporal difference learning.

## The same monkey in a program

Time is divided into moments. At the second one the light goes on, and at the fifth the juice is given.

```python
import numpy as np

value = np.zeros(8)                                       # how much juice is expected from now on
LIGHT, JUICE = 2, 5                                       # the moments of the light and of the juice

def trial(juice=1.0, learn=0.2):
    surprise = np.zeros(8)
    for t in range(1, 8):
        reward = juice if t == JUICE else 0.0
        surprise[t] = reward + value[t] - value[t - 1]    # what came minus what was expected
        if t > LIGHT:                                     # before the light nothing can be known
            value[t - 1] += learn * surprise[t]
    return surprise

show = lambda s: "".join(f"{abs(v) if abs(v) < 0.05 else v:5.1f}" for v in s[1:7])
print("moment         1    2    3    4    5    6")
print("               light          juice")
print("first time ", show(trial()))
for _ in range(8): trial()
print("tenth time ", show(trial()))
for _ in range(300): trial()
print("much later ", show(trial()))
print("no juice   ", show(trial(juice=0.0)))
```

<pre class="gl-out" markdown="0"><code>moment         1    2    3    4    5    6
               light          juice
first time    0.0  0.0  0.0  0.0  1.0  0.0
tenth time    0.0  0.3  0.3  0.3  0.1  0.0
much later    0.0  1.0  0.0  0.0  0.0  0.0
no juice      0.0  1.0  0.0  0.0 -1.0  0.0</code></pre>

The first time (*first time*) the error is at the juice. By the tenth (*tenth time*) it is spread over all the moments from the light to the juice. Much later (*much later*) it is only at the light, because nothing announces it beforehand, and the juice gives zero, because it is expected. If the juice isn’t given (*no juice*), there is −1 at the fifth moment. The first, third and fourth rows are the same three pictures that Schultz saw in the cells.

## Where it is used in AI

In reinforcement learning a program tries actions and gets a reward, for example points in a game. The prediction error tells it which of the many actions deserve the credit. In this way programs have learned to play backgammon and Atari games.

The influence went back as well. In 2020 Will Dabney and colleagues from DeepMind checked an idea from AI on mice, that different cells may make different forecasts, some bold and some cautious. In the recordings they found just such a variety.

## What is still argued about

Not all dopamine cells behave this way. Some answer to movement, some to anything new. In 2022 Huijeong Jeong and colleagues measured dopamine in mice and came to the view that it rather helps to look for the causes of a reward. The dispute isn’t over.

The popular phrase “dopamine is the hormone of happiness” finds no support here. These cells signal that things are going better or worse than expected.
