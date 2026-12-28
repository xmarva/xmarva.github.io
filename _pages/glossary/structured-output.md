---
layout: term
permalink: /glossary/structured-output/
term: structured-output
title: Structured output
aka: Constrained decoding, JSON mode, JSON schema
seo_title: Structured output, how to make a model write valid JSON
seo_description: "How a grammar forbids tokens and why the JSON always comes out valid while the content may not. Real probabilities of GPT-2 step by step, and code."
answer: Before every word the model loses all the tokens that would break the format. It chooses only among the rest, so the JSON always comes out valid. That doesn’t make it true.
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
last_modified_at: 2026-12-28
---

{% include glossary/structured-output.liquid %}

## How it works

The schema is turned into a grammar, and at every step the grammar knows which characters may come now. All the other tokens get a probability of zero.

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

The soup is cold, the waiter is rude, and without an example GPT-2 wrote positive. The JSON is flawless. The model never meant to write JSON at all and gave the curly brace two hundredths of a percent. The grammar led it by the hand, and by the last word it was walking blind.

One finished answer in the prompt was enough for the curly brace to get 94%, and the review was understood correctly. So the format is explained in the prompt first, and the grammar is there as insurance.

| Way | Broken JSON | Wrong fields |
|---|---|---|
| Ask in the prompt | happens | happens |
| JSON mode | never | happens |
| Schema and grammar | never | never |

Even with a grammar an answer can break off in the middle when the tokens run out. That is checked separately.
