---
layout: term
permalink: /glossary/token/
term: token
title: Token
aka: LLM tokens, tokenization
seo_title: What is a token in AI, and how many words is it
seo_description: "What a token is, why other languages cost more than English, and why a model can’t count the letters in strawberry. Cut a sentence the way GPT-4o does."
answer: A token is the piece of text a model reads and writes by. It can be a whole word, a syllable, a space, sometimes half of a letter. Inside the model a token becomes a number, and the letters are never seen.
play:
  order: [0, 1, 2, 3, 4, 5, 6]
  names: [English, Russian, Spanish, Strawberry, Numbers, DNA, Landmark]
  tokens: Tokens
  signs: Characters per token
  size: Tokens in the vocabulary
  note: The sign ␣ stands for a space, and under every piece is its number in the vocabulary. Pieces of letters are in red, given by their bytes. The program that cuts the text is called a tokenizer. These are the models’ real ones, the size of the vocabulary is rounded to thousands. “Landmark” is the long Russian word for one.
draw:
  label: "The word Strawberry. You see ten letters, the tokenizer cuts it into Str, aw and berry, the model gets the numbers 3504, 1134 and 19772."
  see: "what you see"
  cut: "what the tokenizer cuts"
  gets: "what the model gets"
  note: "One word three times over. Only the bottom row reaches the model, and there are no letters left in it."
lessons:
  - url: /blog/2026/transformers-from-scratch-01-tokenization/
    why: "A tokenizer from scratch, first on three words, then on hundreds of thousands of sentences"
  - url: /blog/2025/tokenization/
    why: "A short story of how text learned to be cut"
sources:
  - "Sennrich, R., Haddow, B., & Birch, A. (2016). [Neural machine translation of rare words with subword units](https://arxiv.org/abs/1508.07909). ACL."
  - "Petrov, A., La Malfa, E., Torr, P. H. S., & Bibi, A. (2023). [Language model tokenizers introduce unfairness between languages](https://arxiv.org/abs/2305.15425). NeurIPS."
  - "Rumbelow, J., & Watkins, M. (2023). [SolidGoldMagikarp (plus, prompt generation)](https://www.lesswrong.com/posts/aPeJE8bSo6rAFoLqg/solidgoldmagikarp-plus-prompt-generation). LessWrong."
  - "Land, S., & Bartolo, M. (2024). [Fishing for Magikarp: automatically detecting under-trained tokens in large language models](https://arxiv.org/abs/2405.05417). EMNLP."
near: [byte-pair-encoding, special-tokens, embedding, context-window]
og_image: https://modelsofmind.com/assets/img/glossary/card-token.png
og_image_alt: What is a token in AI, and how many words is it
last_modified_at: 2026-12-29
---

{% include glossary/token.liquid %}

## Why not words, and why not letters

There are too many words. However large the dictionary, tomorrow someone will write “doomscrolled” or make a typo, and the model will walk into a word it doesn’t know.

Letters are few, but a text made of them is terribly long, and every extra position costs the model time and memory.

Tokens lie in between. A frequent word gets a number of its own, a rare one is put together from pieces. There are no unknown words in such a system, since in the worst case a text falls apart into single bytes. The vocabulary is built by a machine, usually [with BPE](/glossary/byte-pair-encoding/), by gluing together what often stands side by side.

## A tax on language

Let’s take one sentence, about a cat that fell asleep on the keyboard, and count.

```python
from transformers import AutoTokenizer

phrases = ["The cat fell asleep on the keyboard.",
           "Кошка уснула на клавиатуре.",
           "El gato se durmió sobre el teclado."]
for name in ("gpt2", "Xenova/gpt-4", "Xenova/gpt-4o"):
    tokenizer = AutoTokenizer.from_pretrained(name)
    counts = [len(tokenizer.encode(phrase)) for phrase in phrases]
    print(name, len(tokenizer), counts)

berry = tokenizer.encode("Strawberry")
print([tokenizer.decode(k) for k in berry], berry)
```

<pre class="gl-out" markdown="0"><code>gpt2 50257 [8, 29, 14]
Xenova/gpt-4 100263 [8, 17, 12]
Xenova/gpt-4o 200000 [8, 10, 10]
['Str', 'aw', 'berry'] [3504, 1134, 19772]</code></pre>

The first three lines give the name of the model, the size of its vocabulary and, in brackets, the number of tokens in the English, the Russian and the Spanish sentence. The last line shows how GPT-4o cuts the word Strawberry, and we’ll come back to it below. The English cat has always been fine with eight tokens. The Russian one needed 29 in 2019, with GPT-2, more than there are characters in the sentence. GPT-2 had seen next to no Russian, and some of the letters were torn in half. Now ten will do.

The difference is anything but academic. You pay by the token, [context](/glossary/ai-agent/#context) is measured in tokens, and a model writes one token at a step. Aleksandar Petrov and colleagues went through many languages and found pairs in which the same text differed in length by a factor of fifteen.

## Why it can’t count letters

Ask a language model how many r’s there are in *strawberry*. For a long time many of them confidently said two.

{% include glossary/token-strawberry.liquid %}

The model sees three numbers, 3504, 1134 and 19772. There are no letters in them, just as there are none in your phone number. And when the word stands in the middle of a sentence, GPT-4o gets a single number, 101830. To answer, it has to remember how the word is spelled, when you and I would simply look.

Arithmetic suffers in the same way. Models have been known to answer that 9.11 is larger than 9.9. The model gets 9.11 as three tokens, “9”, “.” and “11”, and 9.9 as “9”, “.” and “9”. Eleven is larger than nine, and this may be where the mistake comes from.

## How many tokens are there in a text

| | Roughly |
|---|---|
| English | four characters to a token, 750 words to a thousand tokens |
| Russian | slightly more than English in new vocabularies, two or three times more in old ones |
| Spanish | slightly more in new ones, about one and a half times in old ones |
| Code | the indents and the brackets count too |

This is an estimate. Only the model’s own tokenizer knows the exact number, because every model has its own vocabulary, and the same sentence takes a different number of tokens in different models.

## A token the model never learned

Number 43453 in the vocabulary of GPT-2 is SolidGoldMagikarp. It is the name of a Reddit user who was counting to infinity there with a few like-minded people. Those posts got into the texts that the vocabulary was built from and, it seems, hardly at all into the texts for training. So the number exists, and the model never found out what it means. In 2023 Jessica Rumbelow and Matthew Watkins asked models to repeat the name, and the models dodged, insulted them or said some other word. People have been hunting for such tokens ever since.
