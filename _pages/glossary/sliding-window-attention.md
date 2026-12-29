---
layout: term
permalink: /glossary/sliding-window-attention/
term: sliding-window-attention
title: "Sliding-window attention"
aka: "Local attention, SWA"
seo_title: "Sliding-window attention, how it works and what it saves"
seo_description: "How attention works when every token sees only the last few thousand. How far back the model can look, what Mistral, Gemma 3 and gpt-oss do, and code."
answer: "A sliding window limits the attention of a model. Every token (a word or a piece of a word) looks only at the tokens just before it, for example the last four thousand. The memory then stops growing with the text. What was said earlier reaches the model only indirectly, through the words in between."
draw:
  label: "Nine words and a window of four. Every word sees itself and the three words before it."
  cells:
    - { name: "she", cells: ["+", "-", "-", "-", "-", "-", "-", "-", "-"] }
    - { name: "put", cells: ["+", "+", "-", "-", "-", "-", "-", "-", "-"] }
    - { name: "the", cells: ["+", "+", "+", "-", "-", "-", "-", "-", "-"] }
    - { name: "key", cells: ["+", "+", "+", "+", "-", "-", "-", "-", "-"] }
    - { name: "under", cells: ["-", "+", "+", "+", "+", "-", "-", "-", "-"] }
    - { name: "the", cells: ["-", "-", "+", "+", "+", "+", "-", "-", "-"] }
    - { name: "red", cells: ["-", "-", "-", "+", "+", "+", "+", "-", "-"] }
    - { name: "flower", cells: ["-", "-", "-", "-", "+", "+", "+", "+", "-"] }
    - { name: "pot", cells: ["-", "-", "-", "-", "-", "+", "+", "+", "+"] }
  note: "A window of four words. Each row is a word of the sentence, and the columns are the same words in the same order. The filled cells show what the word sees, that is itself and the three words before it. The last word, <em>pot</em>, no longer sees <em>she</em> and <em>key</em>."
lessons:
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "A cache with a window in PyTorch, and the test with Qwen3-0.6B"
  - url: /blog/2026/hybrid-attention/
    why: "Models in which only some layers see the whole text"
sources:
  - "Jiang, A. Q., Sablayrolles, A., Mensch, A., et al. (2023). [Mistral 7B](https://arxiv.org/abs/2310.06825). arXiv."
  - "Beltagy, I., Peters, M. E., & Cohan, A. (2020). [Longformer: the long-document transformer](https://arxiv.org/abs/2004.05150). arXiv."
  - "Gemma Team (2025). [Gemma 3 technical report](https://arxiv.org/abs/2503.19786). arXiv."
  - "OpenAI (2025). [gpt-oss-120b & gpt-oss-20b model card](https://arxiv.org/abs/2508.10925). arXiv."
near: [attention-sink, kv-cache, hybrid-attention, context-window]
og_image: https://modelsofmind.com/assets/img/glossary/card-sliding-window-attention.png
og_image_alt: "Sliding-window attention, how it works and what it saves"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## How far the model can still see

In every layer of a model a word gathers information about the words it can see. This is what [attention](/glossary/self-attention/) is. In the first layer a word sees only its window. But the words it sees have already gathered something from their own windows. So in the second layer it also learns about what was a little further back, and with every layer this distance grows.

```python
import torch

def reach(window, layers, length=40):
    i = torch.arange(length)
    sees = (i[None] <= i[:, None]) & (i[None] > i[:, None] - window)
    seen = torch.eye(length, dtype=torch.bool)
    for _ in range(layers):
        seen = (sees.float() @ seen.float()) > 0        # through the neighbours of neighbours
    return seen[-1].sum().item()

for layers in (1, 2, 4, 8):
    print(layers, "layers:", reach(window=5, layers=layers), "tokens")
```

<pre class="gl-out" markdown="0"><code>1 layers: 5 tokens
2 layers: 9 tokens
4 layers: 17 tokens
8 layers: 33 tokens</code></pre>

The window here is five words long, and every further layer adds four. The language model Mistral 7B has a window of 4,096 tokens and 32 layers, so in its last layer a word can still be influenced by something 131,000 tokens away. But this influence passes through some thirty steps, like a rumour that has been retold many times. The general sense usually survives, and an exact name or number may get lost.

## A memory of constant size

A model stores something for every word it has read, and this store is called [the KV cache](/glossary/kv-cache/). With a window, the words that have left it are no longer needed. The new word is therefore written over the oldest one, and the cache doesn’t grow.

```python
window, slots = 4, [None] * 4
for i, word in enumerate("she put the key under the red flower pot".split()):
    slots[i % window] = word
    print(slots)
```

<pre class="gl-out" markdown="0"><code>['she', None, None, None]
['she', 'put', None, None]
['she', 'put', 'the', None]
['she', 'put', 'the', 'key']
['under', 'put', 'the', 'key']
['under', 'the', 'the', 'key']
['under', 'the', 'red', 'key']
['under', 'the', 'red', 'flower']
['pot', 'the', 'red', 'flower']</code></pre>

The window is four words long here, so there are four places. Each line shows what is in them after the next word has been read. Words and places are counted from zero. The word number $$i$$ goes to the place $$i \bmod 4$$, which is the remainder of $$i$$ divided by four. The words in the store are not in the order of the sentence, and this does no harm, because [the position of a word in the text is stored together with it](/blog/2026/transformers-from-scratch-05-llama/#8-rotary-position-embeddings).

On a text of 32,000 tokens the cache of Mistral 7B is eight times smaller than it would be without a window.

## Which models use it

| Model | Window | In which layers |
|---|---|---|
| Mistral 7B | 4,096 tokens | in all |
| Gemma 3 | 1,024 tokens | in five out of six, the sixth sees the whole text |
| gpt-oss from OpenAI | 128 tokens | in every other layer, the rest see the whole text |

Many models have a window only in some of their layers. The layers with a window follow the nearest words, which costs little. The other layers see the whole text and can find what was said long ago. The authors of Gemma 3 write that the quality hardly suffered from this.

## What happens if a finished model gets a window

In the [lesson on modern language models](/blog/2026/transformer-architectures-06-modern/) we took the small language model Qwen3-0.6B, which was trained without a window, and let it see only the last 512 tokens. While the text was shorter than that, nothing changed. After the 512th token the error of its predictions roughly doubled.

The reason turned out to be the first few tokens of the text. A word always shares out all of its attention, even when no other word is suitable. In training a model gets used to giving the spare attention to the first tokens, and with the window it can’t see them. When we allowed the model to always see the first four tokens, the error went back almost to where it had been. The page about [attention sinks](/glossary/attention-sink/) explains why this happens.
