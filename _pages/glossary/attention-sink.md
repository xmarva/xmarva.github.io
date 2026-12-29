---
layout: term
permalink: /glossary/attention-sink/
term: attention-sink
title: "Attention sink"
aka: "Attention sinks, StreamingLLM"
seo_title: "Attention sinks, why a model stares at the first token"
seo_description: "Why a language model gives most of its attention to the first token, even when it means nothing. A test on GPT-2, the reasons, and what happens without it."
answer: "An attention sink is a token (a word or a piece of a word), usually the very first in the text, to which a model gives most of its attention, although there is nothing useful in it. This happens because all of the attention has to be shared out, even when there is nothing worth looking at."
draw:
  label: "How much of the attention the first word gets in the twelve layers of GPT-2. 18% in the first layer, about 70% or more from the sixth on, 82% in the eleventh."
  rows:
    - { name: "layer 1", width: 18, text: "18%" }
    - { name: "layer 2", width: 33, text: "33%" }
    - { name: "layer 3", width: 32, text: "32%" }
    - { name: "layer 4", width: 48, text: "48%" }
    - { name: "layer 5", width: 54, text: "54%" }
    - { name: "layer 6", width: 72, text: "72%" }
    - { name: "layer 7", width: 70, text: "70%" }
    - { name: "layer 8", width: 79, text: "79%" }
    - { name: "layer 9", width: 71, text: "71%" }
    - { name: "layer 10", width: 78, text: "78%" }
    - { name: "layer 11", width: 82, text: "82%" }
    - { name: "layer 12", width: 68, text: "68%" }
    - { name: "equal shares", width: 13, text: "13%", rest: true }
  note: "What share of their attention the other words of a sentence give to its first word, “The”, in each of the twelve layers of GPT-2. Attention in every layer has several independent parts called heads, and the numbers are averages over all the heads and all the words. The last bar shows what the first word would get if every word shared its attention equally between itself and all the words before it."
lessons:
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "What happens to Qwen3-0.6B when it can’t see the first tokens"
  - url: /blog/2026/transformer-architectures-09-long/
    why: "How attention works on very long texts"
sources:
  - "Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). [Efficient streaming language models with attention sinks](https://arxiv.org/abs/2309.17453). ICLR."
  - "Gu, X., Pang, T., Du, C., Liu, Q., Zhang, F., Du, C., Wang, Y., & Lin, M. (2025). [When attention sink emerges in language models: an empirical view](https://arxiv.org/abs/2410.10781). ICLR."
  - "Barbero, F., Arroyo, Á., Gu, X., Perivolaropoulos, C., Bronstein, M., Veličković, P., & Pascanu, R. (2025). [Why do LLMs attend to the first token?](https://arxiv.org/abs/2504.02732) arXiv."
near: [softmax, sliding-window-attention, self-attention, context-window]
og_image: https://modelsofmind.com/assets/img/glossary/card-attention-sink.png
og_image_alt: "Attention sinks, why a model stares at the first token"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## A test on GPT-2

To understand a word, a model gathers information about the other words and decides how much [attention](/glossary/self-attention/) to give to each. Let us see how it shares it out.

We give GPT-2 the same sentence about a tram four times, and each time we put another first word in front of it. The first words are “The”, “Banana”, a percent sign and “Whereas”. Then we measure what share of their attention the other words give to the first.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="eager").eval()

text = " tram stopped in the middle of the bridge, and the driver got out to look at the river."
for first in ("The", "Banana", "%", "Whereas"):
    ids = tokenizer(first + text, return_tensors="pt")
    with torch.no_grad():
        layers = model(**ids, output_attentions=True).attentions
    share = [a[0, :, 1:, 0].mean().item() for a in layers]        # everyone's look at token 0
    print(f"{first}: layer 1 {share[0]:.0%}, layer 6 {share[5]:.0%}, layer 11 {share[10]:.0%}")
```

<pre class="gl-out" markdown="0"><code>The: layer 1 18%, layer 6 72%, layer 11 82%
Banana: layer 1 15%, layer 6 73%, layer 11 80%
%: layer 1 16%, layer 6 73%, layer 11 81%
Whereas: layer 1 19%, layer 6 71%, layer 11 79%</code></pre>

Every line shows the first word and its share of attention in layers 1, 6 and 11. A banana has nothing to do with a tram, and neither has a percent sign. Still, they get almost as much attention as an ordinary article. So it doesn’t matter which word it is. What matters is that it stands first.

## Why it happens

Attention is shared out with [softmax](/glossary/softmax/), and the shares it gives always add up to one. A model has no way of saying “there is nothing here that I need”.

Imagine a [head of attention](/glossary/multi-head-attention/) that looks for an opening bracket. Brackets are rare, and most of the time there is nothing for it to find. But its attention has to go somewhere, and during training the head gets used to giving it to the first token. In a model that writes text, every word [sees only the words before it](/glossary/causal-mask/). The first token comes before all the others, so all of them can see it.

This explanation has been tested. Xiangming Gu and colleagues trained models in which the shares didn’t have to add up to one. No sinks appeared in them, not even in a model with a billion parameters.

## What it is good for

Every layer of attention mixes a little of the other words into each word. In a model with dozens of layers all the words could end up too much alike. Federico Barbero and colleagues think that the sink protects the model from this. The model makes what the first token passes on to the other words almost zero. So a head that gives it all its attention adds almost nothing to the words, and they stay different.

They counted such heads in Llama 3.1. In the largest version, with 405 billion parameters, almost 80% of the heads work this way.

## What happens if the first token is removed

When a conversation with a model gets too long, the oldest tokens have to be deleted, and the first one goes with them. The quality drops at once. Guangxuan Xiao and colleagues measured this on the model Llama 2 13B. The table gives its [perplexity](/glossary/perplexity/), which shows how badly a model predicts a text, so lower is better.

| What the model sees | Perplexity |
|---|---|
| the last 1,024 tokens | 5,158 |
| the first four tokens and the last 1,020 | 5.40 |
| four line breaks and the last 1,020 tokens | 5.60 |

In the last row of the table the beginning of the text is missing altogether. Four line breaks stand in its place, and the result is almost as good as in the second row. So the model doesn’t need what the first tokens say. It only needs something at the start to which it can give its spare attention.

If the first four tokens are always kept, a model can read a very long text. In the experiment it read through four million tokens, and the quality didn’t drop. The method is called StreamingLLM. It doesn’t make the model remember more. The model still sees only the first four tokens and the last thousand.

## How to read pictures of attention

The attention of a model is often shown as a table in which every row and every column is a word of the text. The brighter the cell, the more attention the word of that row gives to the word of that column. Because of the sink, the column of the first word is almost always the brightest.

This brightness says nothing about the meaning of the first word. It also makes all the other cells look pale. To see how the rest of the words are connected, leave the first column out and rescale the colours without it.
