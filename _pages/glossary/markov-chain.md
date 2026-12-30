---
layout: term
permalink: /glossary/markov-chain/
term: markov-chain
title: "Markov chain"
aka: "Markov process, Markov model"
seo_title: "Markov chain, from Pushkin’s letters to chatbots"
seo_description: "In a Markov chain the next step depends only on where you are now. Markov’s count of 20,000 letters in Python, steady shares, PageRank and language models."
answer: "A Markov chain is a process in which the next step depends only on the present state. How the process got there doesn’t matter. Tomorrow’s weather, a walk through web pages or the next letter of a text can be described this way. If the chain runs for a long time, it forgets where it began, and each state gets its constant share. Markov himself tested such a chain on the letters of a poem, and it is a distant ancestor of language models."
lessons:
  - url: /blog/2024/llms-for-those-who-missed-out/
    why: "What it means to predict the next word"
sources:
  - "Markov, A. A. (2006). [An example of statistical investigation of the text Eugene Onegin concerning the connection of samples in chains](https://doi.org/10.1017/S0269889706001074). Science in Context, 19(4), 591–600. First published in Russian in 1913."
  - "Page, L., Brin, S., Motwani, R., & Winograd, T. (1999). [The PageRank citation ranking: bringing order to the web](https://web.archive.org/web/2024/http://ilpubs.stanford.edu:8090/422/). Stanford InfoLab."
near: [conditional-probability, gpt, matrix-multiplication, perplexity]
og_image: https://modelsofmind.com/assets/img/glossary/card-markov-chain.png
og_image_alt: "Markov chain, from Pushkin’s letters to chatbots"
last_modified_at: 2026-12-30
---

{% include glossary/art/en/markov-chain.liquid %}

## 20,000 letters by hand

In 1913 the Russian mathematician Andrey Markov took “Eugene Onegin”, Pushkin’s novel in verse, and wrote out its first 20,000 letters. Then he counted vowels, consonants and their neighbours by hand. He wanted to show that the law of large numbers, by which shares settle down over time, also works when events depend on one another.

This is what he got. Vowels make up 43% of the text. But after a vowel another vowel comes only in 12.8% of cases, and after a consonant in 66.3%. So the letters aren’t independent, each one influences the next.

## Let the chain run

Now let us forget the poem and keep only these two numbers. At each step we look at the last letter and choose the next one by chance, with Markov’s probabilities.

```python
import random

# Markov's own counts in "Eugene Onegin": the chance that the next letter is a vowel
after = {"vowel": 0.128, "consonant": 0.663}

random.seed(0)
letter, vowels = "vowel", 0
for step in range(1, 1_000_001):
    letter = "vowel" if random.random() < after[letter] else "consonant"
    vowels += letter == "vowel"
print("share of vowels in the chain", round(vowels / step, 3))
print("Markov counted              ", 8638 / 20000)

for start in ("vowel", "consonant"):
    chance = float(start == "vowel")
    path = []
    for _ in range(5):
        chance = chance * after["vowel"] + (1 - chance) * after["consonant"]
        path.append(round(chance, 3))
    print(f"chance of a vowel, start from a {start:9}", path)
```

<pre class="gl-out gl-told" markdown="0"><code>share of vowels in the chain 0.432
Markov counted               0.4319
chance of a vowel, start from a vowel     [0.128, 0.595, 0.345, 0.478, 0.407]
chance of a vowel, start from a consonant [0.663, 0.308, 0.498, 0.397, 0.451]</code></pre>

In a million steps the chain has 43.2% vowels, the same as the poem. Nobody told it this number. It came out by itself from the rule for one step.

The last two lines show how the chain forgets its start. If it begins with a vowel, the next letter is a vowel with a chance of 0.128, and the one after it with a chance of 0.595. From a consonant the row is quite different, 0.663 and 0.308. By the fifth step the two rows have come close, 0.407 and 0.451, and both are moving towards 0.432.

## How it is written

$$P(x_{t+1} \mid x_t, x_{t-1}, \dots, x_1) = P(x_{t+1} \mid x_t)$$

Here $$x_t$$ is the state at step $$t$$, and the vertical line is read as “given”. On the left is the chance of the next step when the entire past is known. On the right only the last state is known. The equality says that the rest of the past adds nothing.

All the chances are put into a table where a row is the present state and a column is the next one. To look two steps ahead, the table is multiplied by itself. This is ordinary [matrix multiplication](/glossary/matrix-multiplication/).

## Where it is used

**Search on the internet.** The first Google ranked pages with a chain. Imagine a person who endlessly clicks random links. The share of time spent on a page is its weight.

**Language.** Before neural networks, phones suggested the next word from the last one or two. A modern [language model](/glossary/gpt/) also gives chances for the next word, only it looks at thousands of words back. If one calls the entire [context window](/glossary/context-window/) a state, this is a Markov chain too, with a monstrous number of states.

**Pictures.** [Diffusion models](/glossary/diffusion-model/) add noise step by step, and each step depends only on the previous picture.

**Difficult probabilities.** Sometimes probabilities can’t be calculated directly. Then one builds a chain whose constant shares are equal to them, lets it run and counts where it goes more often and where less. This is the MCMC method, one of the main tools of statistics.

## Where the simple version fails

A chain that remembers one word writes sentences in which every two neighbours fit together, while the whole makes no sense. In “the keys that I left in the kitchen yesterday are gone” the verb depends on a word eight places earlier. This is why [attention](/glossary/self-attention/) was needed, it can look at any word of the past.
