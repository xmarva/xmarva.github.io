---
layout: term
permalink: /glossary/ai-agent/
term: ai-agent
title: AI agent
aka: LLM agent, agentic AI
seo_title: What an AI agent is and why it fails at long tasks
seo_description: "How the loop of an AI agent works, why 95% success per step becomes 36% over twenty steps, and what context engineering and a harness are."
answer: An AI agent is a language model that works in a loop and can run tools, that is other programs. It picks an action, looks at the result and decides what to do next. This goes on until the task is done or somebody stops it.
play:
  blind: Works blind
  checked: Notices a failure and tries again
  steps: Steps in the task
  chance: A step succeeds
  says: "{reach} of 100 will get to the end."
  note: Each circle is one attempt to do the whole task. A step succeeds or fails on its own, whatever happened before it, and a single failure is enough to lose everything.
lessons:
  - url: /blog/2026/ai-crypto-trading/
    why: "Agents that manage money, and how people talk them into giving it away"
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "How language models got their tools"
sources:
  - "Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2022). [ReAct: synergizing reasoning and acting in language models](https://arxiv.org/abs/2210.03629). ICLR 2023."
  - "Anthropic (2025). [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)."
  - "Lopopolo, R. (2026). [Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/). OpenAI."
near: [mcp, prompt-injection, reasoning-model, prompt-caching]
og_image: https://modelsofmind.com/assets/img/glossary/card-ai-agent.png
og_image_alt: What an AI agent is and why it fails at long tasks
last_modified_at: 2026-12-29
---

{% include glossary/ai-agent.liquid %}

## Why long tasks fail

$$P = p^{\,n}$$

Here $$p$$ is the probability that one step succeeds, $$n$$ is the number of steps and $$P$$ the probability of getting to the end.

A step that succeeds 95% of the time looks reliable. Twenty such steps in a row succeed 36% of the time. If the agent notices a failure and tries once more, a step is lost only after two failures in a row. The same task then gets to the end in 95% of cases.

```python
import random

random.seed(0)

def run(steps, p, retries=0):
    return all(any(random.random() < p for _ in range(retries + 1)) for _ in range(steps))

for steps in (5, 20, 50):
    plain = sum(run(steps, 0.95) for _ in range(100_000)) / 100_000
    checked = sum(run(steps, 0.95, retries=1) for _ in range(100_000)) / 100_000
    print(steps, f"0.95 ** steps = {0.95 ** steps:.3f}   simulated {plain:.3f}   one retry {checked:.3f}")
```

<pre class="gl-out" markdown="0"><code>5 0.95 ** steps = 0.774 simulated 0.776 one retry 0.987
20 0.95 ** steps = 0.358 simulated 0.358 one retry 0.951
50 0.95 ** steps = 0.077 simulated 0.078 one retry 0.881</code></pre>

Every line gives the number of steps, the result of the formula, the share of 100,000 simulated tasks that got to the end, and the same share when a failed step is tried once more. So a good agent needs checks. Tests, an automatic check of the code and a look at its own result cost less than doing all the work again.

## What to keep in view {#context}

A model sees only its context, the text it was given in this call. The longer the context, the worse it remembers the middle, so everything superfluous does harm. Context engineering decides what to show right now. Old tool results are compressed, notes go to a file, and documents are opened when their turn comes.

## The harness {#harness}

Everything around the model is called the harness. It runs the tools, keeps the memory, asks for permission, watches the budget and helps the model go on after a failure. The same model in a good harness and in a bad one behaves like two different employees.

| | Chat | Agent |
|---|---|---|
| How often the model is called | once per answer | many times, until the task is done |
| Who decides what comes next | a person | the model |
| What it can spoil | a text | files, emails, money |
