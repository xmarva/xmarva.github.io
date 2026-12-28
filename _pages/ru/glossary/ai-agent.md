---
layout: term
permalink: /ru/glossary/ai-agent/
term: ai-agent
title: ИИ-агент
aka: AI agent, LLM agent, агентный ИИ
seo_title: ИИ-агент, что это и почему он срывается на длинных задачах
seo_description: "Как устроен цикл ИИ-агента, почему 95 % успеха на шаге превращаются в 36 % на двадцати и что такое инженерия контекста и обвязка."
answer: ИИ-агент — это модель, которой дали инструменты и цикл. Она выбирает действие, смотрит на результат и решает, что делать дальше. Так продолжается, пока задача не решена или пока её не остановят.
play:
  blind: Идёт вслепую
  checked: Замечает сбой и пробует ещё раз
  steps: Шагов в задаче
  chance: Удаётся шаг
  says: "До конца доберутся {reach} из 100."
  note: Каждый кружок — это одна попытка пройти задачу целиком. Шаг удаётся или нет независимо от остальных, и хватает одного провала, чтобы сорвалось всё.
lessons:
  - url: /blog/2026/ai-crypto-trading/
    why: "Агенты с кошельком, и что бывает, когда их уговаривают"
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "Как у языковых моделей появились инструменты"
sources:
  - "Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2022). [ReAct: synergizing reasoning and acting in language models](https://arxiv.org/abs/2210.03629). ICLR 2023."
  - "Anthropic (2025). [Effective context engineering for AI agents](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents)."
  - "Lopopolo, R. (2026). [Harness engineering: leveraging Codex in an agent-first world](https://openai.com/index/harness-engineering/). OpenAI."
near: [mcp, prompt-injection, reasoning-model, prompt-caching]
og_image: https://modelsofmind.com/assets/img/glossary/card-ru-ai-agent.png
og_image_alt: ИИ-агент, что это и почему он срывается на длинных задачах
last_modified_at: 2026-12-28
---

{% include glossary/ai-agent.liquid %}

## Почему длинные задачи срываются

$$P = p^{\,n}$$

Шаг, который удаётся в 95 % случаев, выглядит надёжным. Двадцать таких шагов подряд удаются в 36 %. Если же агент замечает неудачу и пробует ещё раз, провалиться он должен дважды, и та же задача доходит до конца в 95 % случаев.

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

Поэтому хорошему агенту нужны проверки. Тесты, линтер и просмотр собственного результата стоят дешевле, чем вся работа заново.

## Что держать перед глазами {#context}

У модели есть только то, что лежит в контексте. Чем он длиннее, тем хуже она помнит середину, поэтому лишнее вредит. Инженерия контекста решает, что показать прямо сейчас. Старые ответы инструментов сжимают, заметки складывают в файл, а документы открывают, когда до них дошло дело.

## Обвязка {#harness}

Всё, что окружает модель, называют обвязкой, по-английски harness. Она запускает инструменты, ведёт память, спрашивает разрешения, следит за бюджетом и возвращает модель на место после сбоя. Одна и та же модель в хорошей и в плохой обвязке ведёт себя как два разных работника.

| | Чат | Агент |
|---|---|---|
| Сколько раз вызывают модель | один на ответ | пока не закончит |
| Кто решает, что дальше | человек | модель |
| Что может испортить | текст | файлы, письма, деньги |
