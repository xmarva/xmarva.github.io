---
layout: term
permalink: /glossary/gpt/
term: gpt
title: "GPT"
aka: "Generative pre-trained transformer"
seo_title: "GPT, what the letters mean and how the model works"
seo_description: "What GPT stands for, how it guesses the next word, how the models grew from GPT-1 to GPT-3 and how ChatGPT differs from GPT. With examples and code."
answer: "GPT is a family of language models made by OpenAI. The letters stand for generative pre-trained transformer. Generative means that the model writes texts. Pre-trained means that it first learned from a huge number of texts, before it was trained for any particular task. The transformer is the kind of neural network it is built on. A GPT does one thing. It guesses the next word or piece of a word, adds it to the text and guesses again."
draw:
  label: "How GPT-2 continues \"She poured the coffee into a\". Cup 9%, glass 8%, small 8%, bowl 6%."
  rows:
    - { name: "cup", width: 9, text: "9%" }
    - { name: "glass", width: 8, text: "8%", rest: true }
    - { name: "small", width: 8, text: "8%", rest: true }
    - { name: "bowl", width: 6, text: "6%", rest: true }
    - { name: "all other words", width: 68, text: "68%", rest: true }
  note: "The four most probable continuations of <em>She poured the coffee into a</em> according to GPT-2. The remaining 68% is spread over thousands of other words."
lessons:
  - url: /blog/2026/transformer-architectures-04-gpt/
    why: "GPT-2 written in PyTorch, and a GPT that plays chess"
  - url: /blog/2026/transformer-architectures-06-modern/
    why: "Llama, the same idea with newer parts"
sources:
  - "Radford, A., Narasimhan, K., Salimans, T., & Sutskever, I. (2018). [Improving language understanding by generative pre-training](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf). OpenAI."
  - "Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). [Language models are unsupervised multitask learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf). OpenAI."
  - "Brown, T. B., Mann, B., Ryder, N., et al. (2020). [Language models are few-shot learners](https://arxiv.org/abs/2005.14165). NeurIPS."
  - "OpenAI (2023). [GPT-4 technical report](https://arxiv.org/abs/2303.08774). arXiv."
  - "OpenAI (2022). [Aligning language models to follow instructions](https://openai.com/index/instruction-following/). OpenAI blog."
near: [decoder, bert, pretraining, rlhf]
og_image: https://modelsofmind.com/assets/img/glossary/card-gpt.png
og_image_alt: "GPT, what the letters mean and how the model works"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Guessing the next word

GPT works with [tokens](/glossary/token/), that is, words and pieces of words. For any text it gives a probability to every token in its vocabulary, the list of tokens it knows. GPT-2 has 50,257 of them. Let us take three unfinished phrases and look at the four most probable tokens for each.

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2")
gpt2 = AutoModelForCausalLM.from_pretrained("gpt2").eval()

for text in ("She poured the coffee into a", "Once upon a", "2, 4, 6, 8,"):
    ids = tokenizer(text, return_tensors="pt").input_ids
    with torch.no_grad():
        chances = gpt2(ids).logits[0, -1].softmax(dim=-1)
    top = chances.topk(4)
    guesses = [f"{tokenizer.decode(i)} {p:.0%}" for p, i in zip(*top)]
    print(text, "|", ", ".join(guesses))
```

<pre class="gl-out" markdown="0"><code>She poured the coffee into a |  cup 9%,  glass 8%,  small 8%,  bowl 6%
Once upon a |  time 18%,  certain 8%,  moment 3%,  visit 3%
2, 4, 6, 8, |  9 41%,  10 19%,  11 9%,  12 8%</code></pre>

After the bar stand four continuations, each with its probability. For instance, “9 41%” means that the number 9 gets 41%.

After *She poured the coffee into a* many words are possible, so even the best one, *cup*, gets only 9%. For *Once upon a* the model prefers *time*.

The third line is the most telling. After 2, 4, 6, 8 a person would say 10, and GPT-2 gives first place to 9. It continues the line the way similar lines went on in the texts it had read, and there 8 is probably followed by 9 most often.

To write a whole text, the model takes one of the probable tokens, adds it and repeats the calculation. Models that work this way are called [decoders](/glossary/decoder/).

## Why this one task is enough

To guess the next word well, one has to know a lot. *The capital of Japan is* requires a fact, *The keys to the cabinet* requires grammar (*are*, because there are several keys), and the end of a detective story requires an understanding of the plot. So a model that learns to guess better picks up all of this along the way.

In 2020 the authors of GPT-3 showed one more thing. The model can do a new task after seeing a few examples of it in the prompt, the text it is given, without any change to its weights, the numbers it has learned. In their example the prompt has several lines such as `sea otter => loutre de mer` and ends with `cheese =>`. From the examples it is clear that a French word has to follow, *fromage*. This is called [in-context learning](/glossary/in-context-learning/).

## How it grew

| Model | Year | Weights | Reads at once |
|---|---|---|---|
| GPT-1 | 2018 | 117 million | 512 tokens |
| GPT-2 | 2019 | up to 1.56 billion | 1,024 tokens |
| GPT-3 | 2020 | 175 billion | 2,048 tokens |
| GPT-4 | 2023 | not disclosed | 8,192 or 32,768 tokens |

The number of weights can be computed. For this one has to know how many layers, that is, steps of processing, the model has, how long its vectors are, the lists of numbers that describe the tokens, how many tokens its vocabulary has and how many it reads at once.

```python
def weights(layers, width, vocabulary, context):
    # attention, the feed-forward network and LayerNorm
    layer = 12 * width**2 + 13 * width
    return layers * layer + (vocabulary + context) * width + 2 * width

for name, layers, width, context in (("GPT-2 small", 12, 768, 1024),
                                     ("GPT-2 XL", 48, 1600, 1024),
                                     ("GPT-3", 96, 12288, 2048)):
    print(f"{name:12} {weights(layers, width, 50257, context):15,}")
```

<pre class="gl-out" markdown="0"><code>GPT-2 small      124,439,808
GPT-2 XL       1,557,611,200
GPT-3        174,604,259,328</code></pre>

In the program `width` is the length of a vector. Almost all the weights of a layer are in six tables, which together have 12 times `width` squared. For GPT-3 the program gives 174.6 billion, which its paper rounds to 175.

OpenAI has not published the size of GPT-4 or of the later models in ChatGPT. Its report on GPT-4 says that it contains no further details about the architecture, “including model size”. An exception is gpt-oss, two models of 2025 that anyone can download, with 117 and 21 billion weights.

## GPT and ChatGPT

GPT-3 only continued texts. OpenAI gave an example. Asked to explain the moon landing to a six-year-old, GPT-3 wrote more requests of the same kind, to explain gravity and the Big Bang to a six-year-old. A list of similar requests is a natural continuation too.

ChatGPT, released on 30 November 2022, is a program for conversation with a GPT inside. The model was trained further on examples of good answers and on people’s ratings of answers. This is called [RLHF](/glossary/rlhf/), learning from human feedback. It still guesses the next token, only now the most probable continuation of a question is an answer.

Llama, Qwen and DeepSeek, models of other companies, work in the same way, but the name GPT usually refers to the models of OpenAI.
