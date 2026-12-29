---
layout: term
permalink: /glossary/structured-output/
term: structured-output
title: Structured output
aka: Constrained decoding, JSON mode, JSON schema
seo_title: Structured output, how to make a model write valid JSON
seo_description: "How a grammar forbids tokens and why the JSON always comes out valid while the content may not. Real probabilities of GPT-2 step by step, and code."
answer: Structured output makes a model answer in a given format, for example in JSON. At every step all the tokens (words and pieces of words) that would break the format are forbidden, and the model chooses among the rest. So the JSON is always valid in form, but what it says may still be wrong.
play:
  without: Without an example
  with: With one example
  token: Token
  under: less than 0.01%
  says: "Tokens the grammar allows: {allowed} of 50,257. The model takes {pick}, though left to itself it gave it {chance}."
  note: The crossed-out tokens are the ones the model would like to write and the grammar doesn’t let through. Only three answers are allowed, positive, negative and neutral. The probabilities are real, from GPT-2 with 124 million parameters.
lessons:
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "A small model learns to turn voice commands into JSON"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "How a GPT writes a text, token after token"
sources:
  - "Willard, B. T., & Louf, R. (2023). [Efficient guided generation for large language models](https://arxiv.org/abs/2307.09702). arXiv."
  - "Dong, Y., Ruan, C. F., Cai, Y., et al. (2024). [XGrammar: flexible and efficient structured generation engine for large language models](https://arxiv.org/abs/2411.15100). MLSys 2025."
near: [softmax, greedy-decoding, mcp, in-context-learning]
og_image: https://modelsofmind.com/assets/img/glossary/card-structured-output.png
og_image_alt: Structured output, how to make a model write valid JSON
last_modified_at: 2026-12-29
---

{% include glossary/structured-output.liquid %}

## How it works

First you describe what the answer must look like, which fields it has and what values they can take. This description is called a schema. A program turns the schema into a set of strict rules called a grammar. At every step the rules show which characters may come now. The tokens that don’t fit the rules get a probability of zero.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
vocabulary = [tokenizer.decode([i]) for i in range(50_257)]
valid = [' {"sentiment": "%s"}' % word for word in ("positive", "negative", "neutral")]

def write(prompt):
    text = ""
    while text not in valid:
        rest = [v[len(text):] for v in valid if v.startswith(text)]
        allowed = torch.tensor([t != "" and any(r.startswith(t) for r in rest) for t in vocabulary])
        ids = tokenizer(prompt + text, return_tensors="pt").input_ids
        logits = model(ids).logits[0, -1].masked_fill(~allowed, -torch.inf)
        text += vocabulary[logits.argmax()]
    return text

question = "Review: The soup was cold and the waiter was rude.\nSentiment as JSON:"
example = 'Review: I loved every minute of this film.\nSentiment as JSON: {"sentiment": "positive"}\n'
print("no example: ", write(question))
print("one example:", write(example + question))
```

<pre class="gl-out" markdown="0"><code>no example: {"sentiment": "positive"}
one example: {"sentiment": "negative"}</code></pre>

## Form and content

The review complains of cold soup and a rude waiter, and yet, without an example in the prompt, GPT-2 wrote positive. The JSON is flawless. The model never meant to write JSON at all and gave the curly brace two hundredths of a percent. The grammar forced on it all the tokens before the word positive, and the word itself was chosen almost at random.

One finished answer in the prompt was enough for the curly brace to get 94%, and the review was understood correctly. So the format is explained in the prompt first, and the grammar is there as insurance.

| Way | Broken JSON | Fields that aren’t in the schema |
|---|---|---|
| Ask in the prompt | happens | happens |
| JSON mode, which checks only the form | never | happens |
| Schema and grammar | never | never |

Even with a grammar an answer can break off in the middle when it reaches the limit of length, which is set in tokens. So whether the answer is complete has to be checked separately.
