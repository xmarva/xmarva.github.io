---
layout: term
permalink: /glossary/beam-search/
term: beam-search
title: Beam search
aka: Beam width, num_beams
seo_title: "Beam search, and why it beats greedy decoding"
seo_description: "How beam search works, why it carries several versions at once, and why chatbots don’t use it. Five steps of GPT-2, candidate by candidate, and the code."
answer: Beam search carries several unfinished sentences at once and keeps the likeliest of them at every step. A word that looked worse than the others at first gets some time to show where it leads.
play:
  widths: [One beam, Two, Three]
  step: Step
  note: Every candidate that GPT-2 weighed at this step. On the right is the chance of the whole sentence, and those that go on are in colour. A beam is one of the phrases that the model carries on at the same time. With a single beam it simply takes the likeliest word every time, which is called greedy decoding.
draw:
  label: "Two ways after Nobody knows what. The greedy one goes through the hell is going and ends with 0.028%, the other through 's going to happen and ends with 0.46%."
  whole: "whole phrase"
  note: "The number at each line is the chance of the next token. At the fork <em lang=en>the</em> is only a little likelier than <em lang=en>’s</em>, and greedy search takes it. The other branch ends in a far likelier phrase."
lessons:
  - url: /blog/2026/transformers-from-scratch-03-training/
    why: "Greedy decoding, beams and the correction for length in the course’s translation model"
  - url: /blog/2026/transformer-architectures-14-whisper/
    why: "What beams do for speech recognition"
sources:
  - "Lowerre, B. T. (1976). *The Harpy speech recognition system* [Doctoral dissertation, Carnegie Mellon University]."
  - "Stahlberg, F., & Byrne, B. (2019). [On NMT search errors and model errors: cat got your tongue?](https://arxiv.org/abs/1908.10090) EMNLP."
  - "Koehn, P., & Knowles, R. (2017). [Six challenges for neural machine translation](https://arxiv.org/abs/1706.03872). First Workshop on Neural Machine Translation."
  - "Wu, Y., Schuster, M., Chen, Z., Le, Q. V., et al. (2016). [Google’s neural machine translation system: bridging the gap between human and machine translation](https://arxiv.org/abs/1609.08144). arXiv."
near: [greedy-decoding, nucleus-sampling, softmax, bleu]
og_image: https://modelsofmind.com/assets/img/glossary/card-beam-search.png
og_image_alt: "Beam search, and why it beats greedy decoding"
last_modified_at: 2026-12-29
---

{% include glossary/beam-search.liquid %}

## How to hurry and lose

GPT-2 has to continue “Nobody knows”. The likeliest word here is *what*, then *the*, then *hell*, and after five words it has “Nobody knows what the hell is going”. At every step it took the likeliest word.

Now let’s allow it to carry on two phrases at once, that is give it a second beam. It holds on to a spare version with *’s*, which looks worse, and arrives at “Nobody knows what’s going to happen”. This sentence is sixteen times more likely.

{% include glossary/beam-search-tree.liquid %}

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
prompt = tokenizer("Nobody knows", return_tensors="pt").input_ids

def chance(ids):               # the product of the chances of the new words
    logs = model(ids[None]).logits[0, :-1].log_softmax(-1)
    return logs.gather(1, ids[1:, None])[prompt.shape[1] - 1:].sum().exp()

def search(beams, n):
    return model.generate(prompt, num_beams=beams, do_sample=False,
                          max_new_tokens=n, pad_token_id=50256)[0]

for beams in (1, 2, 3):
    ids = search(beams, 5)
    print(beams, tokenizer.decode(ids), f"{chance(ids):.3%}")

for beams in (1, 5):
    ids = search(beams, 40)
    print(beams, tokenizer.decode(ids).replace("\n", " "))
```

<pre class="gl-out gl-told" markdown="0"><code>1 Nobody knows what the hell is going 0.028%
2 Nobody knows what's going to happen 0.463%
3 Nobody knows what's going to happen 0.463%
1 Nobody knows what the hell is going on. "I'm not going to tell you what I'm going to do. I'm not going to tell you what I'm going to do. I'm
5 Nobody knows what's going to happen next, but it's going to be interesting to see what happens next," he said. "It's going to be interesting to see what happens next."</code></pre>

Every line begins with the number of beams, and the first three end with the probability of the phrase.

It is the same in chess. The first move that looks best doesn’t always lead to the best game.

## Why not try everything

Five words from a vocabulary of 50,257 tokens make $$3 \cdot 10^{23}$$ versions. Beam search doesn’t promise to find the best one. It only looks more widely than greedy decoding. It compares the finished phrases by this score.

$$\text{score}(y) = \frac{1}{\lvert y \rvert^{\alpha}} \sum_{t} \log p(y_t \mid y_{<t}, x)$$

Here $$p$$ is the probability the model gives to a token, $$y$$ is a finished phrase, $$y_t$$ is its token number $$t$$, $$y_{<t}$$ is everything before it, and $$x$$ is the source text. Logarithms are added because a computer would round the product of a hundred small numbers to zero. And the sum is divided by the length $$\lvert y \rvert$$ to the power of $$\alpha$$, so that long phrases don’t lose only because they are long. The number $$\alpha$$ is chosen by trial, and the larger it is, the stronger the correction. Every new word can only lower the chances, so without a correction the shortest answers would win.

## How many beams

| Beams | What you get |
|---|---|
| 1 | greedy decoding, fast |
| 4 or 5 | the usual setting for translation and speech recognition |
| 50 and more | often worse than five |

The last row looks like a mistake, and yet it is true. In 2019 Felix Stahlberg and Bill Byrne took the search all the way and found, for every sentence, the likeliest translation of all. In more than half of the cases it was an empty line. The subtitle of their paper asks the model whether the cat got its tongue.

So an incomplete search saves the model from its own preferences.

## Why chatbots don’t use it

Look at the last two lines of the output. Greedy decoding starts going round in circles after a couple of sentences. Five beams found a likelier text, and it goes round in exactly the same way. In free conversation the likeliest continuation tends to be the dullest, and there is more than one good answer. So chatbots pick the next word at random from the likeliest ones, usually [with top-p](/glossary/nucleus-sampling/).

Beams are good where there is almost only one right answer: a translation, a transcript, a caption. They are also expensive. With five beams the model writes five texts at once, and each needs a [KV cache](/glossary/kv-cache/) of its own, a memory of what has been read.

## Where it came from

From speech recognition. In 1976 Bruce Lowerre defended a thesis at Carnegie Mellon about Harpy, a system that understood about a thousand words. The machine had no time to go through every possible sentence, so Lowerre had it follow only the few most likely ones.
