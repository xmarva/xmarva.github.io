---
layout: term
permalink: /glossary/bert/
term: bert
title: "BERT"
aka: "Bidirectional Encoder Representations from Transformers"
seo_title: "BERT, the model that learned by filling in blanks"
seo_description: "How BERT learned a language by guessing hidden words, what it understands and where it goes wrong, how it differs from GPT, and what it is used for."
answer: "BERT is a language model that Google published in 2018. It reads a text as a whole and gives every word a list of numbers that depends on the words around it. It learned this by guessing hidden words in books and in Wikipedia. BERT doesn’t write texts. It is used to search for documents, to sort texts by topic and to find names, dates and other details in them."
draw:
  label: "BERT’s guesses for the hidden word in \"You cut bread with a ...\". Knife 72%, stick 8%, fork 4%."
  rows:
    - { name: "knife", width: 72, text: "72%" }
    - { name: "stick", width: 8, text: "8%", rest: true }
    - { name: "fork", width: 4, text: "4%", rest: true }
  note: "A word is hidden in the sentence <em>You cut bread with a ___</em>. These are BERT’s three best guesses and the probability it gives to each."
lessons:
  - url: /blog/2026/transformer-architectures-01-bert/
    why: "BERT in PyTorch, trained for a real task"
  - url: /blog/2026/transformer-architectures-02-modernbert/
    why: "What has changed in BERT in six years"
sources:
  - "Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). [BERT: pre-training of deep bidirectional transformers for language understanding](https://arxiv.org/abs/1810.04805). NAACL."
  - "Liu, Y., Ott, M., Goyal, N., et al. (2019). [RoBERTa: a robustly optimized BERT pretraining approach](https://arxiv.org/abs/1907.11692). arXiv."
  - "Nayak, P. (2019). [Understanding searches better than ever before](https://blog.google/products/search/search-language-understanding-bert/). Google blog."
  - "Warner, B., Chaffin, A., Clavié, B., et al. (2024). [Smarter, better, faster, longer: a modern bidirectional encoder for fast, memory efficient, and long context finetuning and inference](https://arxiv.org/abs/2412.13663). arXiv."
near: [encoder, gpt, special-tokens, fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-bert.png
og_image_alt: "BERT, the model that learned by filling in blanks"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How it was taught

Take a text, hide some of the words and ask the model to restore them. Nobody has to prepare answers for such an exercise, because they are in the text itself. So a model can learn from billions of words.

BERT works with [tokens](/glossary/token/), that is, words and pieces of words. In every text 15% of them are chosen for guessing. Most of these, 80%, are replaced with the mark `[MASK]`. Another 10% are replaced with a random token, and the last 10% stay as they were. This way the model learns to check the words it is shown as well, and doesn’t expect questions only where it sees `[MASK]`.

```python
import random
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-cased")
text = ("The library closes at six, so Maria took the books home "
        "and read the longest one until midnight.")
tokens = tokenizer.tokenize(text)
random.seed(4)

shown, asked = [], []
for token in tokens:
    if random.random() < 0.15:  # this token has to be guessed
        asked.append(token)
        chance = random.random()
        if chance < 0.8:
            token = "[MASK]"
        elif chance < 0.9:
            token = random.choice(tokenizer.convert_ids_to_tokens(range(1000, 28996)))
    shown.append(token)
print(tokenizer.convert_tokens_to_string(shown))
print("to guess:", asked)
```

<pre class="gl-out gl-told" markdown="0"><code>The [MASK] closes [MASK] six, so Maria took the books [MASK] and read the longest one until midnight.
to guess: ['library', 'at', 'home']</code></pre>

The program prepares one exercise of this kind. Here all three chosen words turned into `[MASK]`. The second line, *to guess*, holds the answers. To guess *library*, one has to read on, because the hints *closes* and *books* come later. To guess *home*, one needs the words before it. This is why BERT takes the words on both sides into account. The first letter of its name stands for *bidirectional*.

There was a second exercise. The model received two sentences and had to say whether the second followed the first in a real text. In 2019 the authors of RoBERTa, an improved version of BERT, showed that the results are as good or slightly better without it.

## What it understands

In our [lesson about BERT](/blog/2026/transformer-architectures-01-bert/) we gave it sentences with one hidden word. Here is its first guess for each and the probability it gives to this guess.

| Sentence | BERT’s guess |
|---|---|
| The capital of Portugal is ___. | Lisbon, 73% |
| The keys to the old cabinet ___ on the kitchen table. | were, 52% |
| The key to the old cabinets ___ on the kitchen table. | was, 41% |
| Birds can ___. | fly, 19% |
| Birds cannot ___. | fly, 37% |

It knows the capital of Portugal. It chooses *were* for *keys* and *was* for *key*, although another noun stands closer. But it hardly notices the *not* in *cannot*. When the sentence is about what birds can’t do, it answers *fly* with even more certainty, 37% against 19%.

## BERT and GPT

Models that read a text and describe it with numbers are called encoders, and those that write are called decoders. GPT, the model inside ChatGPT, is a decoder.

| | BERT | [GPT](/glossary/gpt/) |
|---|---|---|
| What it sees | the words on both sides | only the words before |
| How it learned | by restoring hidden words | by guessing the next word |
| What it gives | a list of numbers for each word | a text |
| Kind of model | [encoder](/glossary/encoder/) | [decoder](/glossary/decoder/) |

BERT came in two sizes, with 110 and 340 million weights, that is, learned numbers. This is little by today’s standards, and it runs on an ordinary computer.

## What it is used for

To do a particular task, BERT is trained a little more on examples of it. This is called [fine-tuning](/glossary/fine-tuning/). In our lesson it learned to find personal data in financial documents this way.

In 2018 it had an average score of 80.5% on GLUE, a set of tests on understanding texts, 7.7 percentage points more than the best model before it. In October 2019 Google wrote that BERT helps its search understand one in ten English queries in the USA.

It has one inconvenient limit. BERT reads up to 512 tokens, so a long document has to be cut into parts. ModernBERT, a newer model of the same kind, reads 8,192.
