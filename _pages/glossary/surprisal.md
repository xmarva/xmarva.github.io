---
layout: term
permalink: /glossary/surprisal/
term: surprisal
title: "Surprisal"
aka: "Self-information, information content, surprise in bits"
seo_title: "Surprisal, how to measure surprise in bits"
seo_description: "Surprisal turns the probability of an event into a number. The rarer the event, the larger it is. The formula, bread with socks in GPT-2 and reading time."
answer: "Surprisal is a number that shows how unexpected an event was. If something was almost certain to happen, it is close to zero, and the rarer the event, the larger it is. It is usually measured in bits. One bit is the surprise of heads in a coin toss, and ten bits is an event that happens about once in a thousand times. The number depends on who makes the forecast. What is news to a stranger may be no surprise at all to those who live there."
draw:
  label: "Surprisal of the last word for the model GPT-2. Bread with butter 4.3 bits, with honey 9.7, with socks 13.9."
  rows:
    - { name: "with butter", width: 31, text: "4.3 bits", rest: true }
    - { name: "with honey", width: 70, text: "9.7 bits" }
    - { name: "with socks", width: 100, text: "13.9 bits" }
  note: "How surprised the language model GPT-2 was by the last word of the sentence “In the kitchen he spread the warm bread with…”. The more bits, the more unexpected the word."
lessons:
  - url: /blog/2026/free-energy-principle/
    why: "Why Friston thinks that living things avoid surprise"
sources:
  - "Shannon, C. E. (1948). [A mathematical theory of communication](https://doi.org/10.1002/j.1538-7305.1948.tb01338.x). Bell System Technical Journal, 27(3), 379–423."
  - "Kutas, M., & Hillyard, S. A. (1980). [Reading senseless sentences: brain potentials reflect semantic incongruity](https://doi.org/10.1126/science.7350657). Science, 207, 203–205."
  - "Smith, N. J., & Levy, R. (2013). [The effect of word predictability on reading time is logarithmic](https://doi.org/10.1016/j.cognition.2013.02.013). Cognition, 128(3), 302–319."
near: [cross-entropy, perplexity, free-energy-principle, brier-score]
og_image: https://modelsofmind.com/assets/img/glossary/card-surprisal.png
og_image_alt: "Surprisal, how to measure surprise in bits"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## From probability to bits

$$S = -\log_2 p$$

$$p$$ is the probability of the event, and $$S$$ is its surprisal in bits. Each halving of the probability adds one bit.

| Event | Probability | Surprisal |
|---|---|---|
| the sun will rise tomorrow | almost 1 | almost 0 |
| heads on a coin | 1/2 | 1 bit |
| a six on a die | 1/6 | 2.6 bits |
| ten heads in a row | 1/1024 | 10 bits |

Why is a logarithm needed? With it, surprises add up. The probabilities of independent events are multiplied, and that is awkward, while their bits are simply added. Ten coins give ten bits.

Claude Shannon made this the basis of information theory in 1948. The more surprising a message, the more bits are needed to pass it on, and what is known beforehand needn’t be passed on at all.

## Bread with socks

In 1980 Marta Kutas and Steven Hillyard gave people sentences with a strange ending, “He spread the warm bread with socks”. About 0.4 seconds after the strange word a large wave appeared in the electrical activity of the brain. It is now known as N400.

Let us see how surprised a language model is by a similar, slightly longer text.

```python
import math, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging; logging.set_verbosity_error()

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2").eval()

def bits(text):                                              # the surprise of every word in bits
    ids = tokenizer(text, return_tensors="pt").input_ids
    with torch.no_grad():
        logp = model(ids).logits.log_softmax(-1)
    words = []
    for i in range(1, ids.shape[1]):
        piece, s = tokenizer.decode(ids[0, i]), -logp[0, i - 1, ids[0, i]].item() / math.log(2)
        if piece.startswith(" "): words.append([piece.strip(), s])
        else: words[-1][0] += piece; words[-1][1] += s       # a word of several pieces, the surprise adds up
    return words

for last in ("butter", "honey", "socks"):
    word, s = bits(f"It was his first day at work. In the kitchen he spread the warm bread with {last}")[-1]
    print(f"{word:8} {s:5.1f} bits   one time in {2 ** s:,.0f}")
```

<pre class="gl-out" markdown="0"><code>butter     4.3 bits   one time in 20
honey      9.7 bits   one time in 822
socks     13.9 bits   one time in 15,014</code></pre>

“Butter” gives 4.3 bits, the model would write it about once in 20 times. “Honey” gives 9.7 and “socks” 13.9, once in fifteen thousand. The model has never seen bread or socks. All it knows comes from the texts it was trained on.

## Where it is used

**In reading research.** People spend longer on unexpected words. In 2013 Nathaniel Smith and Roger Levy showed that each additional bit adds about the same amount of time. From the bits of a language model one can predict where a reader’s eyes will slow down.

**In training language models.** The average surprisal of the next word is the [error](/glossary/cross-entropy/) that is made smaller in training. If it is turned back from bits into a number of choices, one gets [perplexity](/glossary/perplexity/).

**In theories of the brain.** According to the [free energy principle](/glossary/free-energy-principle/), living things try to stay in states that are unsurprising for them. For a fish this means being in water.

## What it doesn’t mean

Surprisal isn’t the feeling of being surprised. Any particular hand of 13 cards has a huge surprisal, about 39 bits, but we don’t gasp at each deal, because we weren’t waiting for anything definite. By one hypothesis, what matters for the feeling is whether our picture of the world has to change.

And it says nothing about importance or truth. A random set of letters is very surprising for a model, and there is no sense in it.
