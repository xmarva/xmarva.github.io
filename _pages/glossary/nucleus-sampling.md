---
layout: term
permalink: /glossary/nucleus-sampling/
term: nucleus-sampling
title: Top-p sampling
aka: Nucleus sampling, top_p
seo_title: "Top-p, top-k and min-p, what is the difference"
seo_description: "What the top_p parameter does, why it makes text livelier, and how it differs from top-k and temperature. Real GPT-2 probabilities and a few lines of code."
answer: Top-p keeps the likeliest words until together they add up to p, and throws the rest away. Then the model draws lots among those that stayed. When it is sure, the choice shrinks to a single word. When it isn’t, hundreds stay in.
play:
  other: all the others
  kept: Tokens kept
  cut: Tokens thrown away
  note: The next word according to GPT-2, which has 50,257 tokens in its vocabulary. The chances of those that stay are scaled up to make 100% again. Compare the coffee and Hamlet at the same p.
draw:
  label: "After To be, or not to top-p keeps one word and top-k five. After Every morning I drink a cup of top-k cuts at the fifth, and top-p goes on to the hundred and forty-ninth."
  hamlet: "To be, or not to…"
  cup: "…drink a cup of…"
  far: "up to no. 149"
  note: "The twelve likeliest tokens of GPT-2 after two phrases. Top-k counts off five anywhere. Top-p takes one word where all is clear, and a hundred and forty-nine where there is a choice."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Three ways to choose a word on the same translation model, the likeliest one, top-k and top-p"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "GPT-2 from scratch, and how it talks at different settings"
sources:
  - "Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2020). [The curious case of neural text degeneration](https://arxiv.org/abs/1904.09751). ICLR."
  - "Fan, A., Lewis, M., & Dauphin, Y. (2018). [Hierarchical neural story generation](https://arxiv.org/abs/1805.04833). ACL."
  - "Nguyen, M. N., Baker, A., Neo, C., Roush, A., et al. (2025). [Turning up the heat: min-p sampling for creative and coherent LLM outputs](https://arxiv.org/abs/2407.01082). ICLR."
near: [softmax, greedy-decoding, beam-search, hallucination]
og_image: https://modelsofmind.com/assets/img/glossary/card-nucleus-sampling.png
og_image_alt: "Top-p, top-k and min-p, what is the difference"
last_modified_at: 2026-12-29
---

{% include glossary/nucleus-sampling.liquid %}

## Why cut off the tail

A model never says no. After “Every morning I drink a cup of” it gives a chance to all 50,257 tokens, including a bracket, a scrap of someone’s surname and the name of a politician. The long list of such unlikely tokens is called the tail. Each of them gets crumbs, but there are tens of thousands of them.

With GPT-2 and this sentence, 6.6% of the probability belongs to tokens that have less than one hundredth of a percent each. Once in fifteen words the draw will pull out something from there. On a page of text that makes about twenty times, and the model will lose its thread, because it then faithfully continues its own oddities.

## How it is computed

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

def top_p(probs, p):
    probs, ids = probs.sort(descending=True)
    keep = probs.cumsum(0) - probs < p      # those before the pile reaches p
    return ids[keep], probs[keep] / probs[keep].sum()

for text in ("Every morning I drink a cup of", "To be, or not to"):
    logits = model(**tokenizer(text, return_tensors="pt")).logits[0, -1]
    for p in (0.5, 0.9, 0.95):
        ids, shares = top_p(logits.softmax(-1), p)
        best = tokenizer.decode(ids[0]).strip()
        print(f"{text}… p={p}: keeps {len(ids)}, “{best}” {shares[0]:.0%}")

story = "The old lighthouse keeper opened the door and"
prompt = tokenizer(story, return_tensors="pt")
for p in (1.0, 0.9, 0.5):
    torch.manual_seed(1)
    out = model.generate(**prompt, do_sample=True, top_k=0, top_p=p,
                         max_new_tokens=22, pad_token_id=50256)
    told = tokenizer.decode(out[0, prompt.input_ids.shape[1]:])
    print(f"p={p}", told.replace("\n", " "))
```

<pre class="gl-out gl-told" markdown="0"><code>Every morning I drink a cup of… p=0.5: keeps 2, “coffee” 71%
Every morning I drink a cup of… p=0.9: keeps 149, “coffee” 52%
Every morning I drink a cup of… p=0.95: keeps 566, “coffee” 49%
To be, or not to… p=0.5: keeps 1, “be” 100%
To be, or not to… p=0.9: keeps 1, “be” 100%
To be, or not to… p=0.95: keeps 1, “be” 100%
p=1.0 up came Sir Ben, principal London burglar. Even though he'd been teased, the young burglar so
p=0.9 up came Sir Ben, and Joseph Renaddal, with trembling fingers, and began to add his credentials to
p=0.5 gave a loud scream. "This is the lighthouse," the man said, as the lighthouse keeper put</code></pre>

The words are lined up from the likeliest down, and their probabilities are added until the sum reaches $$p$$. After “To be, or not to” one word is enough, because *be* has a probability of 96%. The output gives it 100%, because the probabilities of the words that are left are computed anew. After the phrase about the morning cup, 149 words remain at $$p = 0.9$$.

At the bottom are three continuations of one sentence, about a lighthouse keeper who opened the door. At 1.0, up comes Sir Ben, principal London burglar. At 0.9 Sir Ben brings along Joseph Renaddal with trembling fingers. At 0.5 passions cool down, with one scream, and then somebody explains that this is a lighthouse. Which story is better is for you to say.

## How it differs from its neighbours

{% include glossary/nucleus-sampling-cut.liquid %}

| Parameter | What it keeps | When it lets you down |
|---|---|---|
| Temperature | all the words, though it changes the gap between their probabilities | when it is high, unlikely words come up more often |
| Top-k | exactly the k likeliest words | with k = 50, after “To be, or not to” it keeps 49 words too many |
| Top-p | as many as it takes to reach p | lets in too many at a high temperature |
| Min-p | the words whose probability isn’t much smaller than that of the likeliest one | it is new and not available everywhere |

The usual advice is to turn one knob, either the [temperature](/glossary/softmax/) or top-p. Turn both, and it is hard to tell which one spoiled the text.

## What to set

- **Code, extracting data, answers based on documents.** A low temperature, and top-p can be left alone.
- **Ordinary conversation.** From 0.9 to 0.95.
- **Poems and brainstorming.** Closer to one.

Some [reasoning models](/glossary/test-time-compute/#reasoning-models) don’t accept these parameters at all.

## Where it came from

Ari Holtzman and colleagues at the University of Washington noticed something odd. If you always take the likeliest word, the text goes round in circles and repeats itself. People don’t write like that. Every now and then they choose a word the model didn’t expect. Complete freedom gives gibberish, though. Their paper of 2019 is called “The curious case of neural text degeneration”, and within a couple of years its top-p had spread to nearly every model.
