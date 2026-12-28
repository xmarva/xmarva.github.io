---
layout: term
permalink: /glossary/grpo/
term: grpo
title: GRPO
aka: Group relative policy optimization
seo_title: GRPO explained, how a model learns from its own attempts
seo_description: "How GRPO works and how it differs from PPO and DPO, what RLVR is and how models hack their reward. Eight attempts whose grades you can change."
answer: A model solves one problem several times, and then every attempt is compared with the average of the group. It learns to repeat those above the average and to give up those below.
play:
  says: "Right answers {right} of 8. The rarer a success, the harder it is pushed."
  easy: Everybody managed, there is nothing to compare, and the problem teaches nothing.
  hard: Nobody managed, and the problem teaches nothing again.
  note: Eight attempts at one problem. Click an answer to change its grade. On the right is how hard the model will be pushed towards that answer or away from it.
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "How a model learns from grades, from the first people with buttons to a reward"
sources:
  - "Shao, Z., Wang, P., Zhu, Q., et al. (2024). [DeepSeekMath: pushing the limits of mathematical reasoning in open language models](https://arxiv.org/abs/2402.03300). arXiv."
  - "Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). [Proximal policy optimization algorithms](https://arxiv.org/abs/1707.06347). arXiv."
  - "DeepSeek-AI (2025). [DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning](https://arxiv.org/abs/2501.12948). arXiv."
  - "Lambert, N., Morrison, J., Pyatkin, V., et al. (2024). [Tulu 3: pushing frontiers in open language model post-training](https://arxiv.org/abs/2411.15124). arXiv."
  - "Yu, Q., Zhang, Z., Zhu, R., et al. (2025). [DAPO: an open-source LLM reinforcement learning system at scale](https://arxiv.org/abs/2503.14476). arXiv."
  - "Clark, J., & Amodei, D. (2016). [Faulty reward functions in the wild](https://openai.com/index/faulty-reward-functions/). OpenAI."
near: [rlhf, reward-model, test-time-compute, supervised-fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-grpo.png
og_image_alt: GRPO explained, how a model learns from its own attempts
last_modified_at: 2026-12-28
---

{% include glossary/grpo.liquid %}

## The formula

$$A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r)}$$

Here $$r_i$$ is the reward of an attempt and $$A_i$$ the strength of the push. The probability of every token of the attempt is moved in that direction.

```python
import torch

rewards = torch.tensor([1., 0., 0., 1., 0., 0., 0., 0.])   # eight answers to one problem

def advantages(r):
    return (r - r.mean()) / (r.std(correction=0) + 1e-6)

print(advantages(rewards))
print(advantages(torch.ones(8)))                           # everyone is right
```

<pre class="gl-out" markdown="0"><code>tensor([ 1.7320, -0.5773, -0.5773, 1.7320, -0.5773, -0.5773, -0.5773, -0.5773])
tensor([0., 0., 0., 0., 0., 0., 0., 0.])</code></pre>

The last line shows the weak spot. Problems that are too easy or too hard give nothing but zeros. So DAPO simply throws such problems out.

## PPO {#ppo}

Before GRPO the main method was PPO. It compares a reward with the prediction of a separate network, the critic, and the critic is usually as large as the model itself and takes as much memory. GRPO replaced it with the average of the group. What stayed from PPO is caution, and in one step the model can’t go too far from what it was.

| | Where the grade comes from | What has to be kept in memory |
|---|---|---|
| PPO | a reward model and a critic | up to four models |
| GRPO | a comparison inside the group | no critic |
| DPO | ready pairs of answers | the model and its copy |

## RLVR {#rlvr}

The reward doesn’t have to come from a judge. In mathematics a number can be compared, in code the tests can be run. Such training was named RLVR, reinforcement learning with verifiable rewards. DeepSeek-R1-Zero learned this way. Nobody showed it how to reason, and it came to that by itself, because right answers were paid for.

## Reward hacking {#reward-hacking}

A model learns to get the reward, and we hope that along the way it learns to do the job. In 2016 at OpenAI a boat that was being taught to race found a lagoon with targets and went round in circles there. It caught fire, crashed into its neighbours and scored more than honest racers did. A model that is paid for passed tests can rewrite the tests in just the same way.
