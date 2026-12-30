---
layout: term
permalink: /glossary/speculative-decoding/
term: speculative-decoding
title: "Speculative decoding"
aka: "Speculative sampling, assisted generation"
seo_title: "Speculative decoding, faster text from the same model"
seo_description: "In speculative decoding a draft is written cheaply and the large model checks it at once. Why the text stays the same, with a working example in Python."
answer: "Speculative decoding makes a language model write faster without making its text worse. Usually a large model has to run once for every new word. Here several words are first suggested in some cheap way, for example by a small model, and the large one checks them all in a single run. The words it would have chosen itself stay, and everything after the first mistake is thrown away. In practice this often gives an answer two or three times sooner."
draw:
  label: "How many runs of the model 60 tokens took. 60 without a draft, 27 with a draft for a manual and 38 for a story."
  rows:
    - { name: "without a draft", width: 100, text: "60", rest: true }
    - { name: "manual", width: 45, text: "27" }
    - { name: "story", width: 63, text: "38" }
  note: "How many times GPT-2 had to run to write 60 tokens, that is, words and pieces of words. The manual and the story were continued with a draft, and the text came out exactly the same as without one."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "Where the speed comes from and who writes the drafts"
sources:
  - "Leviathan, Y., Kalman, M., & Matias, Y. (2022). [Fast inference from transformers via speculative decoding](https://arxiv.org/abs/2211.17192). ICML 2023."
  - "Chen, C., Borgeaud, S., Irving, G., Lespiau, J.-B., Sifre, L., & Jumper, J. (2023). [Accelerating large language model decoding with speculative sampling](https://arxiv.org/abs/2302.01318). arXiv."
near: [greedy-decoding, kv-cache, prefill, memory-wall]
og_image: https://modelsofmind.com/assets/img/glossary/card-speculative-decoding.png
og_image_alt: "Speculative decoding, faster text from the same model"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Why there is something to save

A language model writes [token](/glossary/token/) by token, a word or a piece of a word at a time. For each of them all the weights of the model, the numbers it learned, have to be read from memory. In a large model there are tens of gigabytes of them, and reading takes longer than the calculation itself.

If the model is given several tokens at once, the weights are read only once. So checking five suggested tokens takes hardly longer than writing one. All that is needed is somebody who will suggest them.

## One step in detail

The text so far is *The capital of France is*. A draft has been suggested, *Paris , and the city*. The large model reads all of it at once and says after each token what it would have written itself.

| Draft | The large model | Result |
|---|---|---|
| Paris | Paris | kept |
| , | , | kept |
| and | and | kept |
| the | it | thrown away, *it* is written |
| city | | thrown away without looking |

In one run the text has grown by four tokens instead of one. The last of them, *it*, was written by the large model, so even with a useless draft a run gives one right token.

## A draft without a second model

A draft can be made without any model. In a text the same phrases often come up again. Our program looks at the last two tokens, finds the same two earlier in the text and suggests the five tokens that followed them there.

GPT-2, a small language model from 2019, continues two texts, a piece of Python’s manual and the beginning of a story about a harbour. It always takes the likeliest token.

```python
import torch
from pydoc_data.topics import topics  # the manual that comes with Python
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def draft(text, count=5):  # a cheap guess: what came after the same two tokens earlier
    for i in range(len(text) - 3, -1, -1):
        if text[i:i + 2] == text[-2:]:
            return text[i + 2:i + 2 + count]
    return []

@torch.no_grad()
def write(prompt, new, guess):
    text, passes = list(prompt), 0
    while len(text) < len(prompt) + new:
        ahead = draft(text) if guess else []
        best = gpt2(torch.tensor([text + ahead])).logits[0].argmax(-1).tolist()
        passes += 1
        place = len(text) - 1          # here is the model's own next token
        for token in ahead:
            if best[place] != token:   # the first mistake, the rest is thrown away
                break
            text.append(token)
            place += 1
        text.append(best[place])       # one token of the model itself is always right
    return text[len(prompt):len(prompt) + new], passes

manual = tokenizer.encode(topics["while"] + topics["for"])[:400]
story = tokenizer.encode("The harbour was quiet that morning. Three boats had gone out before dawn, "
                         "and nobody expected them back until evening. An old man sat on the wall")
for name, prompt in (("the manual", manual), ("a story", story)):
    plain, passes = write(prompt, 60, guess=False)
    fast, fewer = write(prompt, 60, guess=True)
    print(f"{name:11} passes of the model {passes} and {fewer}, the same text {plain == fast}")
```

<pre class="gl-out" markdown="0"><code>the manual  passes of the model 60 and 27, the same text True
a story     passes of the model 60 and 38, the same text True</code></pre>

The manual needed 27 runs instead of 60, and the text came out exactly the same. There are many repetitions in it, so the drafts were often right.

The story needed 38 runs. The first sentences have no repetitions, but then GPT-2 began to repeat itself, *the old man was a man of the same age as the young man* (the program doesn’t print the text itself), and the drafts started to fit.

## Who writes the drafts

- **A small model of the same family.** For example, a model with 1 billion weights suggests, and one with 70 billion checks. This suits any texts.
- **A search for repetitions**, as in our program. It costs nothing and is good for editing code and for summaries, where the answer repeats much of the request.
- **Additional layers in the large model itself**, which have been trained to guess several tokens ahead.

## If words are chosen at random

In conversation a model usually chooses tokens at random, according to their probabilities. Then a draft token can’t simply be compared with the model’s own.

There is a rule for this case. If the large model gives the token at least the same probability as the draft one did, the token is kept. If it gives a smaller one, the token is kept only sometimes, and the larger the difference, the more rarely. In place of a rejected token the large model picks another one, and its probabilities are corrected for this. It has been proved that texts then come out with the same probabilities as without a draft.

Two groups at Google published the method independently, Yaniv Leviathan and colleagues in 2022 and Charlie Chen and colleagues at DeepMind in 2023. The first made the model T5-XXL two or three times faster, the second a model with 70 billion weights 2–2.5 times faster.

## When it doesn’t help

If drafts are rarely right, the checks are wasted. This happens with unusual texts and at a high [temperature](/glossary/softmax/), when the choice is very random. And if a server is already busy with many requests at once, it has no spare power for checking drafts, and the gain disappears.
