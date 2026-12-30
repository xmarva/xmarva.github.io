---
layout: term
permalink: /glossary/tool-calling/
term: tool-calling
title: "Tool calling"
aka: "Function calling, tool use"
seo_title: "Tool calling, how a language model uses programs"
seo_description: "With tool calling a language model asks a program to do what it can’t do itself, such as look up a rate. How it works step by step, with messages in Python."
answer: "Tool calling is a way for a language model to use other programs. The model can only write text. So it is told beforehand which tools there are, and when one is needed, it writes a request in an agreed form, with the name of the tool and the data for it. An ordinary program reads this request, does the work and gives the result back to the model. In this way a chatbot finds out today’s weather, calculates exactly or adds a meeting to a calendar."
draw:
  label: "Who writes each message. The person asks, the model writes a request, the program returns a rate, the model answers."
  cells:
    - { name: "person", cells: ["-How much is 250 euros in dollars?"] }
    - { name: "model", cells: ["+exchange_rate(EUR, USD)"] }
    - { name: "program", cells: ["-1.08"] }
    - { name: "model", cells: ["+270 dollars"] }
  note: "Four messages in one conversation. The model wrote two of them, the request to the tool and the answer. The rate was found by an ordinary program. The rate here is made up."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "How language models got search, a calculator and other tools"
  - url: /blog/2026/ai-crypto-trading/
    why: "What you risk by giving an agent access to money"
sources:
  - "Schick, T., Dwivedi-Yu, J., Dessì, R., et al. (2023). [Toolformer: language models can teach themselves to use tools](https://arxiv.org/abs/2302.04761). NeurIPS."
near: [mcp, ai-agent, structured-output, prompt-injection]
og_image: https://modelsofmind.com/assets/img/glossary/card-tool-calling.png
og_image_alt: "Tool calling, how a language model uses programs"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Four steps

1. **The model is told about the tools.** For each there is a name, a description in ordinary words and a list of the data it needs.
2. **The model asks for a call.** Having read the question, it writes the name of a tool and the data instead of an answer.
3. **The program does the work.** It checks the request, runs the function and gets a result.
4. **The model answers.** The result is added to the conversation, and the model writes an answer from it.

The model itself runs nothing. It only writes a line of text, and what to do with it is decided by the program around the model.

## A whole conversation

Here is how this looks in code. We have one tool, a table of exchange rates. The request of the model is written into the program in advance, so that it can be run without a language model.

```python
import json

def exchange_rate(source, target):                      # a made-up table instead of a real bank
    return {("EUR", "USD"): 1.08, ("USD", "EUR"): 0.93}[source, target]

tools = {"exchange_rate": exchange_rate}
description = {"name": "exchange_rate",
               "description": "How much of the target currency one unit of the source currency costs",
               "parameters": {"source": "three letters, such as EUR", "target": "three letters"}}

# the model has seen the description and the question "How much is 250 euros in dollars?" and wrote this
from_model = '{"name": "exchange_rate", "arguments": {"source": "EUR", "target": "USD"}}'

call = json.loads(from_model)
result = tools[call["name"]](**call["arguments"])
conversation = [
    {"role": "user", "content": "How much is 250 euros in dollars?"},
    {"role": "assistant", "content": from_model},
    {"role": "tool", "content": json.dumps({"rate": result})},
]
for message in conversation:
    print(f"{message['role']:9} | {message['content']}")
print("the model now has what it needs:", 250 * result)
```

<pre class="gl-out gl-told" markdown="0"><code>user      | How much is 250 euros in dollars?
assistant | {"name": "exchange_rate", "arguments": {"source": "EUR", "target": "USD"}}
tool      | {"rate": 1.08}
the model now has what it needs: 270.0</code></pre>

The *description* is what the model sees. From it the model understands what the tool does and what to give it. The line *from_model* is its request. The program turned it into a call of the function `exchange_rate`, got 1.08 and added this to the conversation under the role *tool*. On the left is whose message it is, *user* is the person and *assistant* is the model. The last line is printed by the program itself, which multiplied 250 by 1.08. In a real conversation the fourth message would stand here, the model’s answer “270 dollars”.

Without the tool the model would have named a rate from memory, that is, an old one from its training texts, and with the same confidence.

## Where this ability comes from

A model is taught to call tools on examples, like everything else. In 2023 Timo Schick and colleagues published Toolformer, a model that chose by itself where to insert a call to a calculator or a search. Now almost all large models can do this, and many can ask for several calls at once.

The request may come out broken, for example with a bracket missing. This is prevented by [structured output](/glossary/structured-output/), when the program lets the model write only what fits the form.

## What to watch

- **Write a clear description.** The model chooses a tool by its description, so write there when it is needed and when it isn’t.
- **Return errors in words.** The reply “no such currency, use three letters” lets the model correct itself.
- **Don’t give too many tools.** Among dozens of similar ones the model gets confused more often.
- **Check what is dangerous.** Payments, deletion and sending should wait for a person’s consent, because a request may come from a [prompt injection](/glossary/prompt-injection/) hidden in somebody else’s text.

If a model calls tools many times in a row until the task is done, the model together with the program around it is called an [agent](/glossary/ai-agent/). And so that every program doesn’t have to describe its tools in its own way, there is a common standard, [MCP](/glossary/mcp/).
