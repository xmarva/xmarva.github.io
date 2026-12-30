---
layout: term
permalink: /glossary/chain-of-thought/
term: chain-of-thought
title: "Chain of thought"
aka: "Chain-of-thought prompting, CoT"
seo_title: "Chain of thought, why a model should show its work"
seo_description: "Chain of thought makes a language model write its reasoning step by step before the answer. Why this raises accuracy, tested on a small network in Python."
answer: "A chain of thought is the reasoning that a language model writes down before its answer. In place of naming the result at once, it solves the problem step by step and leaves each intermediate result in the text. Then it can look at these results, as a person looks at notes on paper. In problems with several steps this gives many more right answers. To get such reasoning it is often enough to ask for it in the prompt, the text of the request."
draw:
  label: "Right answers of the same small network in adding up eight digits. 12% when it answers at once, 100% when it writes down each step."
  rows:
    - { name: "at once", width: 12, text: "12%", rest: true }
    - { name: "step by step", width: 100, text: "100%" }
  note: "The same small network learned to add up eight digits in two ways. In the first case it named only the result. In the second it added the digits one at a time and wrote down the last digit of the sum each time."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "What the words “step by step” gave and how a model searched through several ways"
sources:
  - "Wei, J., Wang, X., Schuurmans, D., et al. (2022). [Chain-of-thought prompting elicits reasoning in large language models](https://arxiv.org/abs/2201.11903). NeurIPS."
  - "Kojima, T., Gu, S. S., Reid, M., Matsuo, Y., & Iwasawa, Y. (2022). [Large language models are zero-shot reasoners](https://arxiv.org/abs/2205.11916). NeurIPS."
  - "Turpin, M., Michael, J., Perez, E., & Bowman, S. R. (2023). [Language models don’t always say what they think](https://arxiv.org/abs/2305.04388). NeurIPS."
near: [reasoning-model, self-consistency, test-time-compute, in-context-learning]
og_image: https://modelsofmind.com/assets/img/glossary/card-chain-of-thought.png
og_image_alt: "Chain of thought, why a model should show its work"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Why notes help

A language model writes a text piece by piece, and it spends the same amount of computation on each piece. If the answer has to come at once, all the reasoning must fit into that one portion, whether the problem is easy or hard.

When the model writes down intermediate results, it gets a new portion of computation for each of them. And each result stays in the text, so at the next step the model reads it and goes on from there.

Take a problem. A box holds 12 pencils. A shop had 7 boxes and sold 30 pencils. How many are left? A chain of thought for it looks like this: *7 boxes are 7 · 12 = 84 pencils. After the sale 84 − 30 = 54 are left. The answer is 54.*

## The same network with notes and without them

Let us check this on a neural network, a program that learns from examples. It is a very small [transformer](/glossary/transformer/), the kind of network behind language models. It gets eight digits and has to name the last digit of their sum.

We train it twice in the same way. The first time it learns to write only the answer. The second time it learns to add the digits one at a time and to write down the last digit of the sum each time. The last one written is the answer.

```python
import torch
from torch import nn

COUNT, SIGN = 8, 10  # eight digits to add up, and the number of the sign "="

class Small(nn.Module):  # a transformer with two layers
    def __init__(self, length, width=64):
        super().__init__()
        self.token = nn.Embedding(11, width)
        self.place = nn.Parameter(torch.randn(length, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, 4, 128, 0.0, batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.scores = nn.Linear(width, 10)

    def forward(self, x):
        n = x.shape[1]
        mask = nn.Transformer.generate_square_subsequent_mask(n)
        return self.scores(self.layers(self.token(x) + self.place[:n], mask=mask))

def problems(count, steps):  # digits, then "=", then the last digit of the sum
    digits = torch.randint(0, 10, (count, COUNT))
    sums = digits.cumsum(dim=1) % 10
    sign = torch.full((count, 1), SIGN)
    return torch.cat([digits, sign, sums if steps else sums[:, -1:]], dim=1)

for steps in (False, True):
    torch.manual_seed(0)
    model = Small(2 * COUNT + 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(800):
        x = problems(128, steps)
        scores = model(x[:, :-1])[:, COUNT:]
        nn.functional.cross_entropy(scores.flatten(0, 1), x[:, COUNT + 1:].flatten()).backward()
        optimizer.step()
        optimizer.zero_grad()
    right = problems(1000, steps)
    text = right[:, :COUNT + 1]  # only the problem, the model writes the rest itself
    with torch.no_grad():
        while text.shape[1] < right.shape[1]:
            text = torch.cat([text, model(text)[:, -1:].argmax(-1)], dim=1)
    share = (text[:, -1] == right[:, -1]).float().mean()
    print("with steps     " if steps else "answer at once ", f"right {share:.0%}")
print("a problem", right[0, :COUNT].tolist(), " the model wrote", text[0, COUNT + 1:].tolist())
```

<pre class="gl-out" markdown="0"><code>answer at once  right 12%
with steps      right 100%
a problem [2, 4, 4, 3, 0, 2, 1, 4]  the model wrote [2, 6, 0, 3, 3, 5, 6, 0]</code></pre>

Without steps the network is right in 12% of cases, about as often as if it answered at random, since there are ten possible digits. With steps it is right in all the 1,000 test problems.

The last line shows how it works. For the digits 2, 4, 4 it wrote 2, 6, 0, because 2 + 4 = 6 and 6 + 4 = 10, and only the last digit is written down. Each step is a very simple addition, and the network has learned it. To add up eight digits in one go is much harder for it.

## In large models

Jason Wei and colleagues at Google described this method for large models in 2022. They put eight solved problems with reasoning into the prompt, and PaLM, a model with 540 billion weights (the numbers it learned in training), began to reason in the same way. On a set of school problems it gave 56.9% of right answers in place of 17.9%.

In the same year Takeshi Kojima and colleagues found that the examples can be left out. It was enough to add the words *Let’s think step by step*. On another set of school problems the share of right answers of a GPT-3 model grew from 17.7% to 78.7%.

This way of asking didn’t help smaller language models. In Wei’s experiments most models with fewer than 10 billion weights did worse with a chain of thought, because their reasoning sounded smooth but didn’t make sense.

Today many models have been trained to reason in this way without being asked. They are called [reasoning models](/glossary/reasoning-model/).

## Can the reasoning be believed?

Not always. In 2023 Miles Turpin and colleagues gave models tests in which the right answer in all the examples was the first one, *(A)*. The models began to choose the first answer more often and explained their choice with arguments about the question. None of the explanations mentioned the real reason, the order of the answers in the examples.

So the written reasoning helps to find an answer and to check it, but it doesn’t prove that the model came to the answer in exactly this way.

## When it isn’t needed

A chain of thought takes time and money, because the model writes more text. If the question has one step, such as the capital of a country or the translation of a word, the answer will usually be the same without it.
