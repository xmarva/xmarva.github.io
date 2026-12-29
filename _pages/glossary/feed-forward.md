---
layout: term
permalink: /glossary/feed-forward/
term: feed-forward
title: "Feed-forward network"
aka: "FFN, MLP, feed-forward layer"
seo_title: "Feed-forward network in a transformer and what it stores"
seo_description: "What the feed-forward network does after attention, how many of the model’s weights it holds, and what one of its neurons in GPT-2 responds to, with code."
answer: "A feed-forward network is the part of a transformer that processes tokens one at a time. A token is a word or a piece of a word, and the transformer is the design behind GPT and other language models. First the attention mechanism collects information from the other tokens, then the feed-forward network processes what was collected. In GPT-2 it holds two thirds of the weights of every layer, that is, of the numbers the model has learned."
draw:
  label: "The weights of GPT-2. The feed-forward networks hold 56.7 million, attention 28.3 million, everything else 39.4 million."
  rows:
    - { name: "Feed-forward networks", width: 100, text: "56.7 million" }
    - { name: "Attention", width: 50, text: "28.3 million", rest: true }
    - { name: "Everything else", width: 70, text: "39.4 million", rest: true }
  note: "Where the learned numbers (weights) of the smallest version of GPT-2, a language model by OpenAI, are. The feed-forward networks hold the most. “Everything else” is mainly the table that turns each token into a list of numbers."
lessons:
  - url: /blog/2026/transformers-from-scratch-02-transformer/
    why: "How to write a feed-forward network and put it into a transformer"
  - url: /blog/2026/transformers-from-scratch-05-llama/
    why: "What changes when the network of 2017 is replaced with SwiGLU"
sources:
  - "Vaswani, A., Shazeer, N., Parmar, N., et al. (2017). [Attention is all you need](https://arxiv.org/abs/1706.03762). NeurIPS."
  - "Geva, M., Schuster, R., Berant, J., & Levy, O. (2021). [Transformer feed-forward layers are key-value memories](https://arxiv.org/abs/2012.14913). EMNLP."
  - "Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). [Locating and editing factual associations in GPT](https://arxiv.org/abs/2202.05262). NeurIPS."
  - "Elhage, N., Hume, T., Olsson, C., et al. (2022). [Toy models of superposition](https://arxiv.org/abs/2209.10652). arXiv."
near: [swiglu, activation-functions, self-attention, residual-connection]
og_image: https://modelsofmind.com/assets/img/glossary/card-feed-forward.png
og_image_alt: "Feed-forward network in a transformer and what it stores"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Where it stands in the model

A language model turns every token into a list of numbers, a vector. A transformer is a stack of layers, and each layer changes these vectors in two steps.

The first step is [attention](/glossary/self-attention/), where tokens take information from each other. In *the river overflowed its bank* the vector of *bank* takes something from the vector of *river*, and the model can tell that the edge of the water is meant.

The second step is the feed-forward network. It takes one vector at a time and doesn’t see the neighbours at all. The same network with the same weights processes every token of the text. It is called feed-forward because the numbers only move forward through it, from the input to the output, with no loops.

## What happens inside

A vector in GPT-2 has 768 numbers. The first table of weights turns them into 3,072, four times as many. Each new number is the sum of all 768 old ones, each multiplied by its own weight. Then they all go through an [activation function](/glossary/activation-functions/), a curve that lets large positive numbers through and holds back negative ones. The second table makes 768 numbers again.

$$\text{FFN}(x) = f(x W_1 + b_1)\, W_2 + b_2$$

Here $$x$$ is the vector of the token, $$W_1$$ and $$W_2$$ are the two tables, and $$f$$ is the activation function. The letters $$b_1$$ and $$b_2$$ stand for two more lists of learned numbers, which are simply added.

The curve in the middle is necessary. Two tables in a row with nothing between them do the same work as one. Multiplying by one table and then by another is the same as multiplying once by their product.

Let us count how many weights these networks take up in GPT-2.

```python
from transformers import AutoModelForCausalLM

gpt2 = AutoModelForCausalLM.from_pretrained("gpt2")

def count(parts):
    return sum(p.numel() for part in parts for p in part.parameters())

layers = gpt2.transformer.h
parts = {"feed-forward networks": [layer.mlp for layer in layers],
         "attention": [layer.attn for layer in layers],
         "the whole model": [gpt2]}
for name, part in parts.items():
    print(f"{name:21} {count(part):>11,}")
```

<pre class="gl-out" markdown="0"><code>feed-forward networks  56,669,184
attention              28,348,416
the whole model       124,439,808</code></pre>

The feed-forward networks of all twelve layers hold 56.7 million weights out of 124 million, twice as many as attention and almost half of the whole model.

## What one neuron does

Each of the 3,072 numbers in the middle is called a neuron. When this number becomes large, the neuron is said to respond. The first table decides which text it responds to. The second decides what it then adds to the vector.

In 2021 Mor Geva and colleagues showed that this works like a memory made of pairs. The first table recognises a pattern in the text, and the second makes certain next words more likely.

Here is one neuron of GPT-2. The program counts layers and neurons from zero, so layer 10 is the eleventh of twelve.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()
LAYER, NEURON = 10, 391
mlp = gpt2.transformer.h[LAYER].mlp

# the words this neuron makes more likely
words = gpt2.lm_head.weight - gpt2.lm_head.weight.mean(0)
best = (words @ mlp.c_proj.weight[NEURON]).topk(7).indices
print("suggests", [tokenizer.decode(i).strip() for i in best])

# how strongly it answers to the end of a sentence
answers = []
mlp.act.register_forward_hook(
    lambda module, given, out: answers.append(out[0, -1, NEURON].item()))
for text in ["She lives with her parents and", "He wrote to his mother and",
             "The engine has two valves and", "She bought bread and"]:
    gpt2(**tokenizer(text, return_tensors="pt"))
    print(f"{answers[-1]:5.2f}", text)
```

<pre class="gl-out gl-told" markdown="0"><code>suggests ['relatives', 'brother', 'cousins', 'siblings', 'family', 'cousin', 'nephew']
 2.30 She lives with her parents and
 1.88 He wrote to his mother and
-0.11 The engine has two valves and
-0.13 She bought bread and</code></pre>

The first line lists the words this neuron makes more likely. All seven are about family. Below are four unfinished sentences and the neuron’s response after the last word of each. When the sentence is about parents or a mother, the response is about 2. When it is about an engine or bread, it is close to zero.

We picked this neuron because it is easy to read. Many others respond to several unrelated things at once, and no short name fits them.

## Facts are stored here too

In 2022 Kevin Meng and colleagues looked for the place where a model keeps the fact it needs to finish the sentence *The Space Needle is located in the city of* (it is a tower in Seattle). The main part was played by the feed-forward networks of the middle layers.

Then they changed the weights in one of these networks, and the model began to answer that the Space Needle stands in Paris.

## How it looks in different models

| Model | Numbers in a vector | Inside the network | How the network is built |
|---|---|---|---|
| GPT-2 | 768 | 3,072 | two tables and the [GELU](/glossary/gelu/) curve |
| BERT | 768 | 3,072 | two tables and the GELU curve |
| Llama 2 7B | 4,096 | 11,008 | [SwiGLU](/glossary/swiglu/), three tables |
| Qwen3 0.6B | 1,024 | 3,072 | SwiGLU, three tables |

Some large models keep many feed-forward networks in one layer and send each token to only a few of them. This is called a [mixture of experts](/blog/2026/mixture-of-experts/).
