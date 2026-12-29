---
layout: term
permalink: /glossary/transformer/
term: transformer
title: Transformer
aka: Transformer architecture, the T in GPT
seo_title: "Transformer explained, what happens in each layer of GPT"
seo_description: "How a transformer works, what one block is made of and what GPT-2 predicts after each of its layers. An interactive picture and a working block in PyTorch."
answer: A transformer is a neural network made of identical blocks stacked on top of each other. In every block the words first exchange information with one another, and then each is processed on its own. GPT, Llama, Qwen and nearly everything else that writes or translates today is built this way.
play:
  names: [Tower, Morning, Opposite]
  block: Block
  says:
    - - { from: 1, text: "Grammar and nothing else. “Of” is usually followed by “the”, so there it is." }
      - { from: 6, text: "Geography begins to show. England, Rome, London, and still no Paris." }
      - { from: 10, text: "London leads, with Paris right behind it." }
      - { from: 11, text: "Paris overtakes London by a hair and holds on to the end." }
    - - { from: 1, text: "No sign of breakfast yet, only a habit of putting articles everywhere." }
      - { from: 5, text: "Here come the adjectives. Dry, light, white, as if someone were choosing wine." }
      - { from: 6, text: "Drinks at last, and tea is served first." }
      - { from: 8, text: "Coffee overtakes tea and never gives the lead back." }
    - - { from: 1, text: "The model plays for time with words that would fit anywhere." }
      - { from: 9, text: "It finally got the question. “Cold” and “cooler” run neck and neck." }
      - { from: 11, text: "Cold it is. The last block, for some reason, is less sure." }
  note: The five likeliest next words if you stop GPT-2 halfway and ask what it thinks. After each of the twelve blocks the vector of the last word was turned straight into the probabilities of the next word. The numbers are real.
draw:
  label: "One block of a transformer. Words pass through attention and then through a feed-forward network, and a way round leads past each of them."
  words: words
  vectors: vectors
  attention: attention
  together: all together
  network: network
  alone: one by one
  next: next
  word: word
  times: 12 times over
  note: One block. The dashed line is the way round, along which a word travels exactly as it came. Attention and the network only add something to it.
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "Every part in its turn, and at the end a translator you built yourself"
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "The real GPT-2 from the inside, with its weights and all twelve blocks"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Phuong, M., & Hutter, M. (2022). [Formal algorithms for transformers](https://arxiv.org/abs/2207.09238). arXiv."
  - "Geva, M., Schuster, R., Berant, J., & Levy, O. (2021). [Transformer feed-forward layers are key-value memories](https://arxiv.org/abs/2012.14913). EMNLP."
  - "nostalgebraist (2020). [interpreting GPT: the logit lens](https://www.lesswrong.com/posts/AcKRB8wDpdaN6v6ru/interpreting-gpt-the-logit-lens). LessWrong."
near: [self-attention, feed-forward, residual-connection, positional-encoding, softmax]
og_image: https://modelsofmind.com/assets/img/glossary/card-transformer.png
og_image_alt: "Transformer explained, what happens in each layer of GPT"
last_modified_at: 2026-12-29
---

{% include glossary/transformer.liquid %}

## What happens inside a block

{% include glossary/transformer-block.liquid %}

A word enters the block as a vector, a row of 768 numbers in the case of GPT-2. It makes two stops.

**[Attention](/glossary/self-attention/)** gathers information from the neighbours. A pronoun finds its noun, a verb finds whoever did it. This is the only place in the whole transformer where words learn anything about one another.

**The feed-forward network** works on each word alone. It stretches the vector to four times its width, passes it through an [activation function](/glossary/activation-functions/) and squeezes it back. Almost half of GPT-2’s weights live here, and so, it seems, does a good part of what it knows about the world.

Neither stop replaces the vector. Each one adds a correction to it. That is why a “cup” is still a cup after the twelfth block, only by now it has picked up some details: a morning cup, with something hot in it, most likely coffee.

## The whole block

Here it is, in about twenty lines. To make sure that nothing was forgotten, we put the weights of GPT-2’s first block into ours and compare the answers.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

class Block(nn.Module):
    def __init__(self, width=768, heads=12):
        super().__init__()
        self.heads = heads
        self.ln_1, self.ln_2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.out = nn.Linear(width, width)
        self.wide = nn.Linear(width, 4 * width)
        self.back = nn.Linear(4 * width, width)

    def attention(self, x):                 # the words look at each other
        q, k, v = (part.unflatten(-1, (self.heads, -1)).transpose(0, 1)
                   for part in self.qkv(x).chunk(3, -1))
        mixed = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(mixed.transpose(0, 1).flatten(-2))

    def network(self, x):                   # each one thinks alone
        return self.back(F.gelu(self.wide(x), approximate="tanh"))

    def forward(self, x):                   # both only add to the word
        x = x + self.attention(self.ln_1(x))
        return x + self.network(self.ln_2(x))

gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").transformer
theirs, ours = gpt2.h[0], Block()
pairs = [(ours.ln_1, theirs.ln_1), (ours.ln_2, theirs.ln_2),
         (ours.qkv, theirs.attn.c_attn), (ours.out, theirs.attn.c_proj),
         (ours.wide, theirs.mlp.c_fc), (ours.back, theirs.mlp.c_proj)]
for mine, other in pairs:                   # GPT-2 stores its weight matrices transposed
    mine.weight.data = other.weight.data.t().contiguous()
    mine.bias.data = other.bias.data

tokenizer = AutoTokenizer.from_pretrained("gpt2")
text = "Every morning I drink a cup of"
ids = tokenizer(text, return_tensors="pt").input_ids[0]
with torch.no_grad():
    x = gpt2.wte(ids) + gpt2.wpe(torch.arange(len(ids)))
    a, b = ours(x), theirs(x[None])[0].squeeze(0)
apart = (a - b).abs().max()
print(f"numbers up to {a.abs().max():.0f}, apart by {apart:.0e}")
print(f"weights in a block: {sum(p.numel() for p in ours.parameters()):,}")
```

<pre class="gl-out" markdown="0"><code>numbers up to 83, apart by 8e-06
weights in a block: 7,087,872</code></pre>

Our block was compared with the original one. The numbers in the answer go up to 83, and the two answers differ by eight millionths at most. One block has just over seven million weights.

Twelve of these blocks, at the entrance a table of [embeddings](/glossary/embedding/) with a vector for every token and every position and a [softmax](/glossary/softmax/) at the exit, and you have GPT-2.

## Where the weights go

| Part of GPT-2 | Weights, millions | Share |
|---|---|---|
| Feed-forward networks | 56.7 | 46% |
| Vectors of the tokens | 38.6 | 31% |
| Attention | 28.3 | 23% |
| Vectors of the positions | 0.8 | 1% |

The architecture is famous for its attention and spends most of its weights on the plain layers next to it. Large models lean that way even more, which is why these are the layers that get split into several smaller networks called [experts](/blog/2026/mixture-of-experts/).

## Why it beat everyone else

Before 2017, text was read by recurrent networks, one word at a time, from left to right. By the end of a long sentence its beginning had faded, and the graphics card, made to do a thousand things at once, sat there bored.

A transformer takes in the whole text at once. It loses the order of the words on the way, so the order has to be given back [as a separate hint](/glossary/positional-encoding/). In return every word can look directly at any other, and all of it runs in parallel. The base model of “Attention is all you need”, the paper that introduced the transformer in 2017, learned to translate in twelve hours on eight graphics cards, the big one in three and a half days. At the time that was almost indecently fast.

## Three families

| | What a word sees | What it does | Examples |
|---|---|---|---|
| Encoder | the whole text | understands and searches | BERT |
| Decoder | only what stands to the left | writes | GPT, Llama |
| Encoder and decoder | all of the original, and in its own text only what is to the left | translates, summarizes | T5, Whisper |
