---
layout: term
permalink: /glossary/jailbreak/
term: jailbreak
title: "Jailbreak"
aka: "LLM jailbreak, jailbreaking a chatbot"
seo_title: "AI jailbreak, how chatbots are talked out of their rules"
seo_description: "A jailbreak is a prompt that makes a language model break its own rules. Why such prompts work, how models are protected and how well it helps, with numbers."
answer: "A jailbreak is a request written so that a language model gives an answer it was taught to refuse. For example, a chatbot won’t explain how to make a dangerous substance, but somebody wraps the question in a story, and the bot lets itself be persuaded. The word came from phones, where a jailbreak removes the limits set by the maker. Companies test their models with such requests and build in protection, but it isn’t complete."
draw:
  label: "Share of successful jailbreaks out of 10,000 test prompts. 86% without additional protection and 4.4% with checking programs."
  rows:
    - { name: "no protection", width: 86, text: "86%", rest: true }
    - { name: "protection", width: 4.4, text: "4.4%" }
  note: "What share of 10,000 test jailbreaks got a forbidden answer from Anthropic’s model Claude 3.5 Sonnet without additional protection and with programs that check the question and the answer."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Which attacks on language models exist and how they differ"
sources:
  - "Wei, A., Haghtalab, N., & Steinhardt, J. (2023). [Jailbroken: how does LLM safety training fail?](https://arxiv.org/abs/2307.02483). NeurIPS."
  - "Zou, A., Wang, Z., Carlini, N., et al. (2023). [Universal and transferable adversarial attacks on aligned language models](https://arxiv.org/abs/2307.15043). arXiv."
  - "Sharma, M., Tong, M., Mu, J., et al. (2025). [Constitutional classifiers: defending against universal jailbreaks across thousands of hours of red teaming](https://arxiv.org/abs/2501.18837). arXiv."
near: [prompt-injection, rlhf, supervised-fine-tuning, tool-calling]
og_image: https://modelsofmind.com/assets/img/glossary/card-jailbreak.png
og_image_alt: "AI jailbreak, how chatbots are talked out of their rules"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Where the rules come from

A language model first learns to continue any texts, good ones and bad ones. Then it is taught to answer people, and at this stage it is shown what it should refuse, such as help with a crime. One common way of doing it is [RLHF](/glossary/rlhf/), in which the model learns from people’s comparisons of its answers.

The rules aren’t written into the model as a list that it checks each time. Refusing is a habit learned from examples, like everything else in the model. So a request that doesn’t look like those examples may get past the habit.

## Why it works

In 2023 Alexander Wei, Nika Haghtalab and Jacob Steinhardt named two reasons.

**Two aims are in conflict.** The model has been taught to be helpful, to follow instructions and to play a part if asked. It has also been taught to be safe. A jailbreak is written so that the first aim outweighs the second, for example by asking the model to speak for a character who has no rules.

**Safety has been taught on fewer kinds of text than everything else.** The model can read rare languages, ciphers and odd formats, because there were such texts on the internet. But the examples of refusals were mostly in ordinary words. In an unusual form the model understands the question and doesn’t recognise the danger.

There are also automatic attacks. In 2023 Andy Zou and colleagues showed that a program can pick a string of characters, meaningless to a person, that makes a model agree when it is added to a request. Some strings picked on open models worked on closed ones too.

## How models are protected

Developers do several things at once.

| Protection | What it gives |
|---|---|
| More examples of refusals in training | the model recognises new forms of the same question |
| A separate program that reads the question | a dangerous request doesn’t reach the model |
| A separate program that reads the answer | a dangerous answer doesn’t reach the person |
| People who look for holes on purpose | mistakes are found before others use them |

In 2025 Anthropic measured how much checking programs help. Without them its model gave way in 86% of 10,000 test jailbreaks, and with them in 4.4%. This had a price. The model refused 0.38 percentage points more ordinary requests, and the computation grew by 23.7%.

People attacked an earlier version of this protection as well. In more than 3,000 hours of attempts nobody found one method that would open answers to most of the forbidden questions.

## Too much caution does harm as well

If protection is made very strict, the model begins to refuse harmless questions. *How do I kill a process in Linux?* is a question about computers, *process* there means a running program, but the word *kill* may frighten a cautious filter. So protection is measured by two numbers at once, by how many attacks got through and by how many ordinary questions were refused.

## Jailbreak and prompt injection

In a jailbreak the person who talks to the model attacks its rules. In a [prompt injection](/glossary/prompt-injection/) the person may suspect nothing. The harmful instruction lies in a web page or a letter that the model reads at their request, and the model takes it for an order.

If you build a service on a language model, count on the fact that some day it will be persuaded. Don’t give it passwords or rights that it can do without, and let a person confirm payments, deletions and letters.
