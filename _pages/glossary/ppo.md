---
layout: term
permalink: /glossary/ppo/
term: ppo
title: "PPO"
aka: "Proximal policy optimization"
seo_title: "PPO in reinforcement learning, why the steps are small"
seo_description: "PPO teaches a model with rewards and doesn’t let it change too much at once. The clipped objective in plain words, with numbers and a short PyTorch example."
answer: "PPO is a method of teaching a neural network by rewards. The network makes attempts, the attempts are graded, and the actions from the good ones become more likely. What makes PPO special is a limit on how much the probabilities may change in one update. Without the limit the network quickly forgets everything except one lucky action. PPO was used to teach language models to give answers that people like."
draw:
  label: "Probabilities of four answers after one update. Without a limit 99, 1, 0 and 0%. With PPO’s limit 31, 31, 19 and 19%."
  rows:
    - { name: "A, no limit", width: 99, text: "99%", rest: true }
    - { name: "B, no limit", width: 1, text: "1%", rest: true }
    - { name: "A, with a limit", width: 31, text: "31%" }
    - { name: "B, with a limit", width: 31, text: "31%" }
  note: "There are four answers, A, B, C and D, each with a probability of 25%. In one batch of attempts A turned out to be the best and B good. The picture shows how probable A and B became after the update."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "The stage of training a chat model at which PPO is used"
sources:
  - "Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). [Proximal policy optimization algorithms](https://arxiv.org/abs/1707.06347). arXiv."
  - "Ouyang, L., Wu, J., Jiang, X., et al. (2022). [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155). NeurIPS."
near: [grpo, dpo, reward-model, rlhf]
og_image: https://modelsofmind.com/assets/img/glossary/card-ppo.png
og_image_alt: "PPO in reinforcement learning, why the steps are small"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Learning by rewards

In ordinary training a network is shown the right answer. In reinforcement learning there is no right answer, there is only a grade. The network tries something and is told how good it was, as a dog gets a treat for a trick.

The network in such training is called a policy. It gives a probability to each possible action. For a language model an action is the next [token](/glossary/token/), a word or a piece of a word. If the grade is good, the probability of the actions taken is raised, and if it is bad, lowered.

## What goes wrong without a limit

Attempts are expensive. A language model has to write whole answers, so one would like to use each batch of attempts more than once.

But the grades say what was good for the network as it was during the attempts. If we make many steps, small changes of the network, on the same attempts, the network moves far away from its former self, and the old grades no longer suit it.

## The same update with a limit and without

Suppose there are four answers and each has a probability of 25%. We made eight attempts, two with each answer. The grades say how much better or worse than usual an answer was. For A it is 1, for B 0.5, for C −0.5 and for D −1.

Let us make 200 steps on these eight attempts, first without a limit and then with one.

```python
import torch

scores = torch.zeros(4)            # four possible answers, all equally likely
old = scores.softmax(0)            # the model before the update

# one batch of eight attempts: which answer was given and how good it turned out to be
answers = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
advantage = torch.tensor([1.0, 0.5, -0.5, -1.0, 1.0, 0.5, -0.5, -1.0])

def train(clip, steps=200):
    new = scores.clone().requires_grad_()
    optimizer = torch.optim.SGD([new], lr=0.5)
    for _ in range(steps):         # many small steps on the same eight attempts
        ratio = new.softmax(0)[answers] / old[answers]
        gain = ratio * advantage
        if clip:
            limited = ratio.clamp(1 - clip, 1 + clip) * advantage
            gain = torch.minimum(gain, limited)
        (-gain.mean()).backward()
        optimizer.step()
        optimizer.zero_grad()
    return new.softmax(0)

show = lambda p: "  ".join(f"{x:4.0%}" for x in p.tolist())
print("before       ", show(old))
print("without limit", show(train(clip=None)))
print("limit 0.2    ", show(train(clip=0.2)))
```

<pre class="gl-out" markdown="0"><code>before         25%   25%   25%   25%
without limit  99%    1%    0%    0%
limit 0.2      31%   31%   19%   19%</code></pre>

Without a limit answer A got 99%, and the network almost stopped trying the others. Answer B was good too, but it is practically gone. And all this because of eight attempts, in which A might simply have been lucky.

With a limit of 0.2 the good answers grew to 31% and the bad ones fell to 19%. After that the network makes new attempts, gets new grades and moves a little further.

## The formula

$$r = \frac{p_{\text{new}}}{p_{\text{old}}}, \qquad G = \min\big(r A,\; \text{clip}(r,\, 1 - \varepsilon,\, 1 + \varepsilon)\, A\big)$$

Here $$p_{\text{old}}$$ is the probability of an action before the update, $$p_{\text{new}}$$ is its probability now, and $$r$$ is their ratio, so 1.2 means that the probability has grown by a fifth. $$A$$ is the grade of this action, and training makes the gain $$G$$ larger. The function min takes the smaller of two numbers, and clip doesn’t let $$r$$ go outside the bounds, and $$\varepsilon$$ (epsilon) sets them. With 0.2 the bounds are 0.8 and 1.2.

When the probability of a good answer has grown by 20%, from 25 to 30%, the gain stops growing, and there is no reason to raise it further. In our example the probabilities stopped changing after four steps, and the other 196 did nothing. It came out as 31% because a step doesn’t stop exactly at the bound.

John Schulman and colleagues at OpenAI published the method in 2017. They tried several bounds on seven tasks with simulated robots, and 0.2 was better than 0.1 and 0.3.

## PPO in language models

PPO was used to train InstructGPT, the predecessor of ChatGPT. Its answers were graded by a [reward model](/glossary/reward-model/), a network that imitates the choice of people.

This is expensive. Besides the model itself, one has to keep in memory its former copy, the reward model and a critic, a network that predicts the usual grade. So simpler methods have appeared. [GRPO](/glossary/grpo/) does without the critic, and [DPO](/glossary/dpo/) does without attempts at all.
