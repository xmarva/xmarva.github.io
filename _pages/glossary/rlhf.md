---
layout: term
permalink: /glossary/rlhf/
term: rlhf
title: RLHF and DPO
aka: Reinforcement learning from human feedback and direct preference optimization
seo_title: RLHF and DPO, learning from human preferences
seo_description: "How RLHF works, what a reward model is and how DPO differs. The losses in PyTorch, what Ziegler et al. (2019) and InstructGPT found, and a reward model to try."
answer: RLHF teaches a model people’s taste. They are shown two answers to one question and choose the better, and the model gets used to writing what gets chosen. First a reward model learns from these choices to give scores to answers, and then the language model learns to earn higher scores. DPO does without it and trains the language model directly on pairs of answers.
play:
  question: Why is the sky blue?
  pieces:
    - Great question!
    - Air scatters blue light more strongly than red.
    - In the same way short waves bounce off a pier, and long ones roll past it.
    - Blue at 450 nm is scattered almost six times as strongly as red at 700 nm.
  start: Which answer do you like better? Press it.
  first: That is your first choice. Before it the model knew nothing about you.
  even: Here the model could only guess, the chances were even.
  right: "The model expected this, with a probability of {n}."
  wrong: "A surprise. The model gave this choice a probability of {n}."
  done: The model is ready. Of the eight possible answers it would pick this one for you.
  best: The best, in its view
  worst: The worst
  round: "{n} of {all}"
  taste: What the model has learned about your taste
  features: [Praise the question, Give a comparison, Give numbers]
  restart: Start over
  note: This is a reward model in miniature. It has three weights, and after each of your choices it fits them again by the formula on this page. Everything is computed in your browser and sent nowhere.
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "All three stages that a chat model goes through"
sources:
  - "Bradley, R. A., & Terry, M. E. (1952). [Rank analysis of incomplete block designs](https://doi.org/10.1093/biomet/39.3-4.324). *Biometrika*, 39(3–4), 324–345."
  - "Christiano, P., Leike, J., Brown, T. B., Martic, M., Legg, S., & Amodei, D. (2017). [Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741). NeurIPS."
  - "Ziegler, D. M., Stiennon, N., Wu, J., Brown, T. B., Radford, A., Amodei, D., Christiano, P., & Irving, G. (2019). [Fine-tuning language models from human preferences](https://arxiv.org/abs/1909.08593). arXiv."
  - "Ouyang, L., et al. (2022). [Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155). NeurIPS."
  - "Rafailov, R., Sharma, A., Mitchell, E., Ermon, S., Manning, C. D., & Finn, C. (2023). [Direct preference optimization: your language model is secretly a reward model](https://arxiv.org/abs/2305.18290). NeurIPS."
near: [lora, prompt-tuning, beam-search, qlora]
og_image: https://modelsofmind.com/assets/img/glossary/card-rlhf.png
og_image_alt: RLHF and DPO, learning from human preferences
last_modified_at: 2026-12-29
---

{% include glossary/rlhf.liquid %}

## How it is done

1. Take a model that can already answer and ask it for several answers to every question.
2. People compare the answers in pairs. For Llama 2, 1,418,091 such comparisons were collected.
3. A reward model is trained on the comparisons. It reads an answer and gives it a score.
4. The language model is trained further by reinforcement learning. It writes answers, gets scores for them and changes so that the scores go up. Care is taken that its answers don’t become too different from those of the original model.

## How a choice becomes a score

$$P(a \text{ beats } b) = \sigma\big(r(a) - r(b)\big) \qquad L = -\log \sigma\big(r(a) - r(b)\big)$$

Here $$a$$ and $$b$$ are two answers, $$r$$ is the score of an answer and $$P$$ the probability that a person chooses the first. The sigmoid $$\sigma$$ turns any number into a probability between 0 and 1. $$L$$ is the loss, which training brings down. Only the difference matters, and the larger it is, the surer the prediction. Ralph Bradley and Milton Terry came up with this in 1952, long before computers had opinions.

## RLHF vs DPO

| | RLHF | DPO |
|---|---|---|
| Data | comparisons of answers | the same comparisons |
| Reward model | trained separately | not needed |
| How the language model learns | writes new answers and gets scores for them | reads ready-made pairs, as in ordinary training |
| Examples | InstructGPT, Llama 2-Chat | TinyLlama-Chat |

```python
import torch
import torch.nn.functional as F


def reward_loss(better, worse):  # the reward model's scores of the two answers
    return -F.logsigmoid(better - worse).mean()


def dpo_loss(better, worse, old_better, old_worse, beta=0.1):
    # log-probabilities of the two answers: of the model in training and of its frozen copy
    gain = (better - old_better) - (worse - old_worse)
    return -F.logsigmoid(beta * gain).mean()


t = torch.tensor
print(reward_loss(t([2.0]), t([0.5])))  # the scores agree with the person
print(reward_loss(t([0.5]), t([2.0])))  # and disagree
print(dpo_loss(t([-40.0]), t([-42.0]), t([-40.0]), t([-42.0])))  # before the first step
print(dpo_loss(t([-35.0]), t([-50.0]), t([-40.0]), t([-42.0])))  # the better one grew likelier
```

<pre class="gl-out" markdown="0"><code>tensor(0.2014)
tensor(1.7014)
tensor(0.6931)
tensor(0.2410)</code></pre>

The first two numbers are the loss of the reward model. When its scores agree with the person’s choice, the loss is 0.2014, and when they don’t, 1.7014.

The last two numbers are the loss of DPO. This method compares the model being trained with a copy whose weights stay fixed. Before the first step they are the same, and the loss is $$\log 2 \approx 0.6931$$. When the better answer becomes likelier for the model, the loss falls, here to 0.2410.

## What the first papers showed

- **Christiano et al., 2017.** A program learned to play Atari games and to move simulated robots from comparisons of short clips. People looked at less than one percent of what it did.
- **Ziegler et al., 2019, Fine-Tuning Language Models from Human Preferences.** The same method was applied to a language model. To change the style of a story 5,000 comparisons were enough, and people preferred the new model to the original 86% of the time. Summaries needed 60,000, and there the model fell into the habit of copying whole sentences.
- **InstructGPT, 2022.** This is the name of models trained further on people’s preferences. People liked the answers of such a model with 1.3 billion parameters better than those of GPT-3, which has 175 billion.

## How often people disagree

Quite often. The labellers of InstructGPT agreed with each other 73% of the time. The authors of the Ziegler paper, choosing the best of four answers, agreed in about 60% of cases. A model takes over the taste of the people who were asked, disagreements included.
