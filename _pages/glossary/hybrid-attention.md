---
layout: term
permalink: /glossary/hybrid-attention/
term: hybrid-attention
title: "Hybrid attention"
aka: "Hybrid models, linear and ordinary attention together"
seo_title: "Hybrid attention in Qwen3-Next, Kimi Linear and Jamba"
seo_description: "Why new language models keep ordinary attention in one layer out of four. How Qwen3-Next, Kimi Linear and Jamba are laid out and how much memory they save."
answer: "In a model with hybrid attention, most layers keep what they have read in a memory of constant size, and a few layers use ordinary attention, which remembers every word. The model handles long texts at a lower cost and can still find an exact name or number in them."
draw:
  label: "Layers of three hybrid models. Qwen3-Next has 48 layers and ordinary attention in every fourth, Kimi Linear has 27 layers, seven of them with ordinary attention, Jamba has 32 layers, four of them with ordinary attention."
  strips:
    - { name: "Qwen3-Next", cells: ["-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+"] }
    - { name: "Kimi Linear", cells: ["-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "-", "+", "-", "-", "+"] }
    - { name: "Jamba", cells: ["-", "-", "-", "-", "+", "-", "-", "-", "-", "-", "-", "-", "+", "-", "-", "-", "-", "-", "-", "-", "+", "-", "-", "-", "-", "-", "-", "-", "+", "-", "-", "-"] }
  note: "Each cell is one layer of a model, from the first to the last. The purple cells are layers with ordinary attention, the pale ones are layers with a memory of constant size. The layouts are taken from the models’ config files."
lessons:
  - url: /blog/2026/hybrid-attention/
    why: "How hybrid models are built, with experiments and a comparison of nine models"
  - url: /blog/2026/transformer-architectures-10-mamba/
    why: "Mamba, the layer most of Jamba is made of"
sources:
  - "Lieber, O., Lenz, B., Bata, H., et al. (2024). [Jamba: a hybrid Transformer-Mamba language model](https://arxiv.org/abs/2403.19887). arXiv."
  - "Kimi Team (2025). [Kimi Linear: an expressive, efficient attention architecture](https://arxiv.org/abs/2510.26692). arXiv."
  - "Qwen Team (2025). [Qwen3-Next: towards ultimate training & inference efficiency](https://www.alibabacloud.com/blog/602580). Alibaba Cloud blog."
  - "Arora, S., Eyuboglu, S., Timalsina, A., et al. (2024). [Zoology: measuring and improving recall in efficient language models](https://arxiv.org/abs/2312.04927). ICLR."
  - "MiniMax (2025). [Why did MiniMax M2 end up as a full attention model?](https://huggingface.co/blog/MiniMax-AI/why-did-m2-end-up-as-a-full-attention-model) Hugging Face blog."
near: [linear-attention, mamba, sliding-window-attention, latent-attention]
og_image: https://modelsofmind.com/assets/img/glossary/card-hybrid-attention.png
og_image_alt: "Hybrid attention in Qwen3-Next, Kimi Linear and Jamba"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Why mix two kinds of layers

After reading a novel you remember what it is about. If you need the exact words of a letter in chapter five, you have to open the book again.

A hybrid model has both ways of remembering. Most of its layers compress what they have read into a memory of constant size, with [linear attention](/glossary/linear-attention/) or [Mamba](/blog/2026/transformer-architectures-10-mamba/#3-selectivity). Such a memory takes the same small space for a text of any length and keeps the general sense well, but it may mix up the digits of a phone number. A few layers use [ordinary attention](/glossary/self-attention/). It stores every word and will find the number, but the longer the text, the more memory it needs.

Why are a few layers enough? Simran Arora and colleagues compared models with ordinary attention and models without it. It turned out that 82% of the difference in quality came from one thing. The models without attention were worse at repeating what had already been mentioned in the text. A few layers that can do this make up for most of the difference.

## How much memory it saves

```python
def cache(attention_layers, kv_heads, head, tokens=128_000):
    return 2 * attention_layers * kv_heads * head * 2 * tokens / 2**30     # GiB, 16-bit numbers

print(f"Qwen3-32B, 64 layers of attention: {cache(64, 8, 128):.1f} GiB")
print(f"Qwen3-Next, 12 of 48: {cache(12, 2, 256):.1f} GiB")
```

<pre class="gl-out" markdown="0"><code>Qwen3-32B, 64 layers of attention: 31.2 GiB
Qwen3-Next, 12 of 48: 2.9 GiB</code></pre>

This is the memory two models need for the words of one conversation of 128,000 tokens. Qwen3-32B has ordinary attention in all of its 64 layers. Qwen3-Next has it in 12 layers out of 48, and each of these layers stores half as many numbers per word. The other 36 layers together take 36 MiB, less than four hundredths of a GiB, whatever the length of the text.

## The order of the layers matters too

In [the article on hybrid attention](/blog/2026/hybrid-attention/) we trained small models of four layers on a simple task. The model reads 32 pairs, and in each the first half serves as a question and the second as its answer. Then it gets the questions alone and has to recall the answers. The layers without ordinary attention use Gated DeltaNet, a kind of [linear attention](/glossary/linear-attention/).

| Where the ordinary attention is | Correct answers |
|---|---|
| in all four layers | 100% |
| only in the second layer | 100% |
| only in the fourth, the last one | 12% |
| nowhere | 2% |

The models in the second and the third row consist of the same layers and differ only in their order. With attention in the second layer the model answered everything, with attention in the last layer almost nothing. We don’t know for certain why. In the time given for training the model with attention in the last layer never learned to find the right pair.

These are tiny models and an artificial task, so the numbers can’t be carried over to real models. But they show that it isn’t enough to count the layers with attention. Their places matter as well.

## Not everyone has switched

The language model MiniMax-Text-01 had ordinary attention in one layer out of eight. In the next one, MiniMax-M2, the developers returned it to all 62 layers. They explained that small hybrids did as well in tests as ordinary models, but large ones turned out weaker at problems that need several steps of reasoning.

The teams of Qwen and Kimi went on with hybrids, with ordinary attention in about one layer out of four. There is no agreement yet. A hybrid is a good choice when it matters most to process long texts cheaply. Ordinary attention is better when accuracy matters more.
