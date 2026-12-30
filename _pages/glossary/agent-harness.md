---
layout: term
permalink: /glossary/agent-harness/
term: agent-harness
title: "Agent harness"
aka: "Agent scaffolding, harness engineering"
seo_title: "Agent harness, the program around a language model"
seo_description: "An agent harness runs the tools, keeps the memory and asks for permission while a language model decides. Why the same model works better in a good one."
answer: "An agent harness is an ordinary program in which a language model works when it carries out a task by itself. The model decides what to do next, and the harness does it. It runs the tools, shows the model their results and errors, keeps notes, asks a person for permission and stops the work if it has dragged on. An agent is a model together with its harness, and the result depends on both."
draw:
  label: "Share of tasks solved by the same model GPT-4 Turbo. 11% with an ordinary terminal and 18% with the harness SWE-agent."
  rows:
    - { name: "ordinary terminal", width: 61, text: "11%", rest: true }
    - { name: "SWE-agent", width: 100, text: "18%" }
  note: "What share of 300 tasks was solved by one and the same model, GPT-4 Turbo. The tasks were real bugs in programs. In the first case the model worked in an ordinary terminal, in the second in the harness SWE-agent."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "How a language model got its first tools"
  - url: /blog/2026/ai-crypto-trading/
    why: "What people did to agents that were given money"
sources:
  - "Yang, J., Jimenez, C. E., Wettig, A., et al. (2024). [SWE-agent: agent-computer interfaces enable automated software engineering](https://arxiv.org/abs/2405.15793). NeurIPS."
near: [ai-agent, tool-calling, context-engineering, mcp]
og_image: https://modelsofmind.com/assets/img/glossary/card-agent-harness.png
og_image_alt: "Agent harness, the program around a language model"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What a harness does

A language model receives a text and writes a text, and that is all. For it to fix a program, somebody has to open files, run tests and give the model what came out. This is done by the harness, step by step.

1. It puts together a request from the task, the rules and what has happened so far.
2. It gets the model’s decision, for example “open the file report.txt”.
3. It checks whether this is allowed, does it and writes down the result.
4. It repeats this until the model says that everything is ready or the limit of steps is reached.

## A small harness

Here is such a program in thirty lines. In place of a real model it has a ready list of decisions, so one can see what the harness itself does.

```python
files = {"report_2026.txt": "Income 120, costs 95"}

def read(name):
    return files[name]

def delete(name):
    del files[name]
    return "deleted"

tools, need_a_person = {"read": read, "delete": delete}, {"delete"}

# what the model wants at each step; here it is a ready list in place of a real model
wishes = iter([("read", "report.txt"), ("read", "report_2026.txt"), ("delete", "report_2026.txt"),
               ("finish", "Income is higher than costs by 25")])

def run(limit):
    for step in range(1, limit + 1):
        name, value = next(wishes)
        if name == "finish":
            print(step, "answer:", value)
            return
        if name in need_a_person:
            result = "refused, a person has to allow this"
        else:
            try:
                result = tools[name](value)
            except KeyError:
                result = f"no file {value}, there are {list(files)}"
        print(step, f"{name}({value}) ->", result)
    print("stopped, the limit of steps is reached")

run(limit=10)
```

<pre class="gl-out" markdown="0"><code>1 read(report.txt) -&gt; no file report.txt, there are ['report_2026.txt']
2 read(report_2026.txt) -&gt; Income 120, costs 95
3 delete(report_2026.txt) -&gt; refused, a person has to allow this
4 answer: Income is higher than costs by 25</code></pre>

In the first step the model asked for a file that doesn’t exist. The harness didn’t break down. It answered with words and named the files that there are, and in the second step the model opened the right one. It says that the income is 120 and the costs are 95.

In the third the model wanted to delete the file. Deleting is on the list of actions that need a person’s consent, so the harness refused. In the fourth the model gave its answer, and the work ended. If it had not, the harness would have stopped it after the tenth step.

## How much depends on it

In 2024 John Yang and colleagues from Princeton measured this. They gave the model GPT-4 Turbo 300 real bugs from open-source programs. When it worked in an ordinary terminal, it fixed 11% of them. Then they made a harness for it, SWE-agent, with convenient commands for viewing and editing files and with a check that rejects an edit if it breaks the syntax of the program. The same model fixed 18%.

## What makes a good one

- **Errors that can be understood.** The model has to learn what is wrong and what can be done.
- **Checks.** After an edit the harness runs the tests itself and shows the result.
- **Limits.** The number of steps, the money and the time are limited, or else an agent may repeat the same thing for hours.
- **Permissions.** Reading is free, and payments, deletion and sending need a person’s consent.
- **A record.** Every step is written down, so that one can find where the agent went wrong.

What to show the model at each step is a separate art, and it is called [context engineering](/glossary/context-engineering/). Tools are connected to a harness by a common standard, [MCP](/glossary/mcp/).

When an agent works badly, read its record first. Often the model decided sensibly, but the harness gave it a message that couldn’t be understood or didn’t show the error.
