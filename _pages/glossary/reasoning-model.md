---
layout: term
permalink: /glossary/reasoning-model/
term: reasoning-model
title: "Reasoning model"
aka: "Reasoning LLM, thinking model"
seo_title: "Reasoning model, an AI that thinks before it answers"
seo_description: "What a reasoning model is, how it is trained with rewards for right answers, how much better it solves problems and when an ordinary model is enough."
answer: "A reasoning model is a language model that has been trained to write a long draft before its answer. In the draft it tries different ways, notices its own mistakes and goes back, and then it gives a short result. Such models solve hard problems in mathematics and programming much better than ordinary ones. The price is time and money, because the draft may be many times longer than the answer."
draw:
  label: "Share of right answers in a mathematics competition for school students, AIME 2024. GPT-4o 12%, o1 with one attempt 74%, o1 with a vote of 64 attempts 83%."
  rows:
    - { name: "GPT-4o", width: 12, text: "12%", rest: true }
    - { name: "o1, one attempt", width: 74, text: "74%" }
    - { name: "o1, 64 attempts", width: 83, text: "83%" }
  note: "How many problems of AIME 2024, a hard mathematics competition for school students, two models of OpenAI solved. GPT-4o answers almost at once, o1 first writes a draft. In the last row the most frequent of 64 answers was taken."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Slow thinking in language models a few months before the first reasoning model"
sources:
  - "OpenAI. (2024). [Learning to reason with LLMs](https://openai.com/index/learning-to-reason-with-llms/)."
  - "DeepSeek-AI. (2025). [DeepSeek-R1: incentivizing reasoning capability in LLMs via reinforcement learning](https://arxiv.org/abs/2501.12948). arXiv."
near: [chain-of-thought, test-time-compute, rlvr, grpo]
og_image: https://modelsofmind.com/assets/img/glossary/card-reasoning-model.png
og_image_alt: "Reasoning model, an AI that thinks before it answers"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What a draft looks like

Let us take a well-known puzzle. A bat and a ball cost 1 dollar 10 cents together. The bat costs a dollar more than the ball. How much is the ball?

Many people say 10 cents at once. Here is what a draft of a reasoning model might be like.

*If the ball is 10 cents, the bat is 1 dollar 10 cents. Together that is 1 dollar 20 cents, too much. Let me go another way. Let the ball cost x cents. A dollar is 100 cents. Then the bat costs x + 100, and together 2x + 100 = 110. So x = 5. Check: 5 + 105 = 110. The ball costs 5 cents.*

There is everything here that distinguishes such a model. It made a guess, checked it, found a mistake, chose another way and checked the result again. In a hard problem such a draft may take thousands of words.

## How it is trained

An ordinary model can also reason step by step if asked, and this is called a [chain of thought](/glossary/chain-of-thought/). A reasoning model has been trained for it separately, with rewards.

The model is given problems whose answers can be checked by a program, for example in mathematics or programming. It solves each of them many times. The attempts that led to a right answer are rewarded, and after that the model writes such drafts more often. This is [reinforcement learning](/glossary/grpo/), and with an automatic check it is called [RLVR](/glossary/rlvr/).

DeepSeek described this in detail in 2025. Its model R1-Zero wasn’t shown any examples of reasoning. It only got rewards for right answers and for separating the draft from the answer in the way it was asked. At the beginning of the training it solved 15.6% of the problems of AIME, a mathematics competition for school students, and at the end 77.9%. Its drafts grew longer by themselves, and in one of them the authors found the words *Wait, wait*, after which the model went back and checked its solution.

## How much better it is

OpenAI published the first widely known reasoning model, o1, in September 2024. Of the 15 problems of AIME 2024 the ordinary model GPT-4o solved 1.8 on average and o1 solved 11.1.

The gain is largest where there are many steps and the result can be checked. In questions about facts a draft helps little. If the model hasn’t met a fact in training, it won’t find it by reasoning.

## What it costs

You usually pay for the draft as well as for the answer, and you have to wait until it is finished. So in many services one can choose how long the model should think.

| Task | What to use |
|---|---|
| Translate a letter, find a date in a text | an ordinary model |
| Find a mistake in a program | a reasoning model |
| Plan a trip with many conditions | a reasoning model |
| Name the capital of a country | an ordinary model |

The draft isn’t always shown to the user, and what is shown may be a short retelling. Also, it doesn’t always tell honestly how the model came to its answer. The page about the [chain of thought](/glossary/chain-of-thought/) describes an experiment about this.
