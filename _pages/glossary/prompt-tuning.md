---
layout: term
permalink: /glossary/prompt-tuning/
term: prompt-tuning
title: "Prompt tuning"
aka: "Soft prompt, prefix tuning"
seo_title: "Prompt tuning, a request made of trained numbers"
seo_description: "Prompt tuning puts a few trained vectors before the text and leaves the model alone. How five vectors teach GPT-2 to name capitals, with code in Python."
answer: "Prompt tuning is a way of teaching a language model a new task without changing the model itself. Usually we explain the task to a model in words, in the prompt, that is, the text of the request. Here lists of numbers are put in place of the words, and training finds them by itself. They mean nothing to a person, but the model reacts to them as to a clear instruction. Only a few thousand numbers have to be trained."
draw:
  label: "How many of ten new capitals GPT-2 names. None without the trained vectors, all ten with them."
  rows:
    - { name: "without vectors", width: 0, text: "0 of 10", rest: true }
    - { name: "with five vectors", width: 100, text: "10 of 10" }
  note: "The language model GPT-2 gets the name of a country and a colon. Without trained vectors it doesn’t understand what is wanted. With five vectors trained on twelve other countries it names the capitals of ten new ones."
lessons:
  - url: /blog/2025/adapters/
    why: "Prompt tuning in Python and its place among ten methods"
sources:
  - "Lester, B., Al-Rfou, R., & Constant, N. (2021). [The power of scale for parameter-efficient prompt tuning](https://arxiv.org/abs/2104.08691). EMNLP."
  - "Li, X. L., & Liang, P. (2021). [Prefix-tuning: optimizing continuous prompts for generation](https://arxiv.org/abs/2101.00190). ACL."
near: [embedding, lora, ia3, fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-prompt-tuning.png
og_image_alt: "Prompt tuning, a request made of trained numbers"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Vectors in place of words

A language model works with [tokens](/glossary/token/), that is, words and pieces of words. Before it begins, each token is replaced with a vector, a list of numbers from a large table. GPT-2, a small language model of 2019, has 768 numbers in each.

When we write a request in words, we can choose only vectors from this table. But the model doesn’t check where a vector came from. So one can put before the text a few vectors of one’s own with any numbers in them. These are called a soft prompt.

One can begin with any numbers. In our program these are the vectors of five random tokens. Then the model is shown examples with answers, the error is computed, and the corrections go only to these vectors. The model itself stays as it was.

## Five vectors that ask for the capital

Let us give GPT-2 a line such as *Germany:* and see what comes next. We put five vectors before the line and train them on twelve countries with their capitals. Then we test them on ten others.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

known = {"France": "Paris", "Japan": "Tokyo", "Italy": "Rome", "Egypt": "Cairo",
         "Russia": "Moscow", "Cuba": "Havana", "Greece": "Athens", "Iraq": "Baghdad",
         "Peru": "Lima", "Ireland": "Dublin", "Austria": "Vienna", "Kenya": "Nairobi"}
new = ["Germany", "Spain", "Poland", "Iran", "Norway",
       "Portugal", "Syria", "Turkey", "Afghanistan", "Belgium"]

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval().requires_grad_(False)

def scores(prompt, country):  # the scores of the next token
    ids = tokenizer(f" {country}:", return_tensors="pt").input_ids
    vectors = torch.cat([prompt, gpt2.transformer.wte(ids)[0]])  # the prompt goes first
    return gpt2(inputs_embeds=vectors[None]).logits[0, -1]

def answers(prompt):
    return [tokenizer.decode(scores(prompt, country).argmax()) for country in new]

torch.manual_seed(0)
# five vectors to train, at first they are the vectors of five random tokens
start = gpt2.transformer.wte.weight[torch.randint(0, 50257, (5,))]
prompt = start.clone().requires_grad_()
optimizer = torch.optim.Adam([prompt], lr=0.03)
print("before", answers(prompt[:0]))
for epoch in range(20):
    for country, capital in known.items():
        right = torch.tensor(tokenizer.encode(f" {capital}")[:1])
        torch.nn.functional.cross_entropy(scores(prompt, country)[None], right).backward()
    optimizer.step()
    optimizer.zero_grad()
print("after ", answers(prompt))
print("numbers trained", prompt.numel())
```

<pre class="gl-out gl-told" markdown="0"><code>before ['\n', '\n', '\n', '\n', '\n', '\n', '\n', '\n', '\n', '\n']
after  [' Berlin', ' Madrid', ' Warsaw', ' Tehran', ' Oslo', ' Lisbon', ' Damascus', ' Ankara', ' Kabul', ' Brussels']
numbers trained 3840</code></pre>

In the line *before* there is the first token the model writes after each of the ten countries without the vectors. It is always `\n`, a new line. The model doesn’t know what is wanted.

In the line *after* there are the capitals of all ten, though none of these countries was in the training. The vectors couldn’t have taught GPT-2 where Oslo is. It had read about it before, and five vectors were enough to tell it what we were asking about.

This took 3,840 trained numbers, five vectors of 768. The model has 124 million of its own.

The task was chosen to suit GPT-2. What the model doesn’t know at all, a soft prompt will hardly teach it.

## Comparison with other ways

Brian Lester and colleagues at Google described the method in 2021. In their work it lost to the training of the whole model when the model was small. With a model of 11 billion numbers the results were equal.

In [our comparison](/blog/2025/adapters/#the-same-task-ten-ways) on BERT, a model that reads texts and has 110 million numbers, prompt tuning came last. It gave 85.5% of right answers, and the training of the whole model 91.4%.

| | What is trained | What it is good for |
|---|---|---|
| A prompt in words | nothing | trying things out, no examples needed |
| Prompt tuning | a few vectors before the text | large models, many small tasks |
| Prefix tuning | vectors before every layer | the same, but with more influence |
| [LoRA](/glossary/lora/) | small tables inside the model | most tasks |

[Prefix tuning](/blog/2025/adapters/#prompt-tuning-and-prefix-tuning) is a similar way. There the trained vectors are added at every layer, that is, at every stage of processing.

## What is inconvenient

One can’t read a soft prompt. If the model behaves strangely, there are only numbers to look at.

A soft prompt fits only the model it was trained with. In another one the same numbers mean something else.

It has an advantage too. One copy of a model can serve many tasks at once, because each request simply brings its own few vectors.
