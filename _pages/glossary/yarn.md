---
layout: term
permalink: /glossary/yarn/
term: yarn
title: "YaRN"
aka: "Yet another RoPE extension method"
seo_title: "YaRN, how a model reads texts longer than in training"
seo_description: "Why a language model breaks down in a text longer than those it was trained on, what YaRN changes, how much it helps, and how to switch it on in Qwen3."
answer: "YaRN lets a language model read texts several times longer than those it was trained on, with little or no extra training. Many models mark the place of a word by a turn. The numbers that describe the word are turned like the hands of a clock, and the further the word is from the beginning of the text, the larger the angle. In a very long text there are angles the model never saw in training. YaRN turns the hands more slowly, and the angles stay familiar."
draw:
  label: "The error of TinyLlama in guessing the next token. In the first 1,024 tokens it is 2.25 without YaRN and 2.36 with it. After 8,192 tokens it is 8.92 without YaRN and 3.00 with it."
  rows:
    - { name: "First 1,024 tokens", width: 25, text: "2.25", rest: true }
    - { name: "the same with YaRN", width: 26, text: "2.36" }
    - { name: "After 8,192 tokens", width: 100, text: "8.92", rest: true }
    - { name: "the same with YaRN", width: 34, text: "3.00" }
  note: "How the small language model TinyLlama reads passages from eight books. Each passage is 16,384 tokens long (tokens are words and pieces of words), and in training the model saw no more than 2,048 at once. The bars show how badly it guesses the next token, so a short bar is better. At the start of a passage YaRN changes almost nothing, and far from the start it brings the error down to a third."
lessons:
  - url: /blog/2026/transformer-architectures-09-long/
    why: "YaRN and other methods in code, with a comparison"
sources:
  - "Peng, B., Quesnelle, J., Fan, H., & Shippole, E. (2023). [YaRN: efficient context window extension of large language models](https://arxiv.org/abs/2309.00071). arXiv."
  - "Chen, S., Wong, S., Chen, L., & Tian, Y. (2023). [Extending context window of large language models via positional interpolation](https://arxiv.org/abs/2306.15595). arXiv."
  - "Qwen Team. [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B). Model card."
  - "DeepSeek-AI (2024). [DeepSeek-V3 technical report](https://arxiv.org/abs/2412.19437). arXiv."
near: [rope, context-window, positional-encoding, fine-tuning]
og_image: https://modelsofmind.com/assets/img/glossary/card-yarn.png
og_image_alt: "YaRN, how a model reads texts longer than in training"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What goes wrong in a long text

Most models learn the order of words from [RoPE](/glossary/rope/). It takes the numbers that describe a word in pairs and turns each pair like the hand of a clock. The further the word is from the beginning, the larger the angle. Fast hands go round every few words. Slow ones need tens of thousands of words for one turn.

If a model is trained on texts of 2,048 tokens (words and pieces of words), its slow hands never go all the way round. The model gets to know only a small part of the dial. In a longer text these hands move on, into the part it has never seen, and the model starts guessing almost at random.

Let us check this on the small model Pythia-160m, which was also trained on texts of 2,048 tokens. We’ll have it read the long help text that is built into Python.

```python
import torch
from pydoc_data.topics import topics  # Python's own help, a long text
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

NAME = "EleutherAI/pythia-160m"  # trained on texts of 2,048 tokens
text = "\n".join(topics.values())
ids = AutoTokenizer.from_pretrained(NAME)(
    text, return_tensors="pt").input_ids[:, :8192]

def error(**stretch):
    config = AutoConfig.from_pretrained(NAME)
    config.rope_parameters.update(stretch)
    model = AutoModelForCausalLM.from_pretrained(NAME, config=config)
    with torch.no_grad():
        chances = model(ids).logits[0, :-1].log_softmax(-1)
    loss = -chances.gather(1, ids[0, 1:, None])[:, 0]
    return f"up to 2,048: {loss[:2047].mean():.2f}, after 4,096: {loss[4095:].mean():.2f}"

print("as trained", error())
print("with YaRN", error(rope_type="yarn", factor=4.0,
                         original_max_position_embeddings=2048))
```

<pre class="gl-out" markdown="0"><code>as trained up to 2,048: 2.49, after 4,096: 7.66
with YaRN up to 2,048: 2.70, after 4,096: 2.97</code></pre>

The upper line is the model as it was trained, and the lower one is the same model with YaRN. The first number in a line is the average error on the first 2,048 tokens, and the second is the error on everything after the 4,096th.

The error shows how badly the model guesses the next token. An error of 2.49 means that it hesitates as if between twelve equally likely tokens, and 7.66 as if between two thousand. With YaRN the error in the far part of the text is 2.97, as if between twenty tokens.

Nobody trained the model for this. Only the settings changed. `rope_type` switches YaRN on, `factor` says how many times longer the texts may become, and `original_max_position_embeddings` says how long they were in training.

## What YaRN changes

It leaves the fast hands alone. In training they went round many times, so the model knows all their angles. They are also the ones that tell neighbouring words apart.

It slows the slow hands down by as many times as `factor` says. If the factor is eight, the hand gets to the sixteen-thousandth word at the angle where it used to be at the two-thousandth. The model knows this angle.

The hands in between are slowed down in part, so that the speed doesn’t change abruptly from one hand to the next.

```python
import math
import torch

def yarn(d, base, window, factor, fast=32, slow=1):
    speed = base ** (-torch.arange(0, d, 2) / d)  # radians a token, by pairs
    # the number of the pair that makes so many turns in the window
    pair = lambda turns: (d * math.log(window / (turns * 2 * math.pi))
                          / (2 * math.log(base)))
    first, last = max(math.floor(pair(fast)), 0), min(math.ceil(pair(slow)), d - 1)
    # 0 keeps the speed, 1 slows the pair down by the whole factor
    slowed = ((torch.arange(d // 2) - first) / (last - first)).clamp(0, 1)
    return speed * (1 - slowed) + speed / factor * slowed, 0.1 * math.log(factor) + 1

speed, sharper = yarn(d=64, base=10_000, window=2048, factor=8)
before = 10_000 ** (-torch.arange(0, 64, 2) / 64)
print([round(x, 2) for x in (speed / before).tolist()])
print(f"queries and keys are multiplied by {sharper:.3f}")
```

<pre class="gl-out gl-told" markdown="0"><code>[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.93, 0.87, 0.8, 0.73, 0.66, 0.6, 0.53, 0.46, 0.39, 0.33, 0.26, 0.19, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12]
queries and keys are multiplied by 1.208</code></pre>

The list shows what part of its former speed each of the 32 pairs has kept, from the fastest to the slowest. The first nine turn as before. The last eleven turn eight times slower (one eighth is 0.125, and Python rounded it to 0.12). The numbers 32 and 1 in the code are the limits the authors chose. A pair that made more than 32 turns over a training text keeps its speed, and a pair that made less than one is slowed down by the whole factor, here eight times.

There is one more change. Before guessing the next token, the model decides which of the words it has read matter now, and divides its [attention](/glossary/self-attention/) among them. The shares always add up to 100%, so in a long text each word gets less.

The shares are calculated by comparing two lists of numbers, a query and a key. YaRN multiplies both by a number a little larger than one, here by 1.208. The difference between the words that matter and all the others grows, and the ones that matter get their share back.

## Can the model really use a text this long?

A small error doesn’t yet mean that the model will find something in a long text. In the [lesson on long texts](/blog/2026/transformer-architectures-09-long/) we hid a five-digit number in one and asked TinyLlama to name it. With YaRN it found the number in texts twice as long as in training. In texts four times as long it succeeded in 30% of cases, and in texts eight times as long it never did.

That is why the authors of models usually train them a little more after switching YaRN on. For Llama 2 the authors of YaRN needed only 400 steps. In one step the model reads a portion of texts, and its numbers are corrected a little. After that it could read 64,000 tokens instead of 4,096.

## How other methods compare

In the same lesson we made TinyLlama read texts eight times longer than in training. We tried several methods and didn’t train it further. The table shows its error in guessing the next token.

| Method | What it does | First 1,024 tokens | After 8,192 tokens |
|---|---|---|---|
| No changes | | 2.25 | 8.92 |
| Position interpolation | slows all the hands down equally | 5.46 | 5.67 |
| NTK-aware scaling | the slower the hand, the more it is slowed down | 2.38 | 7.00 |
| The rule of Llama 3.1 | leaves the fast hands alone and slows the slow ones down | 2.39 | 3.67 |
| YaRN | does the same and also multiplies queries and keys by a number a little larger than one | 2.36 | 3.00 |

Position interpolation spoils even the beginning of the text, because neighbouring words become hard to tell apart. It needs further training to work well.

## How to switch it on

DeepSeek-V3 and gpt-oss were trained on texts of 4,096 tokens. Then YaRN made the texts they can read longer, 40 times for DeepSeek-V3 and 32 times for gpt-oss. In them it is always on, and you don’t have to do anything.

In Qwen3 it is up to you. The model Qwen3-8B reads 32,768 tokens. With YaRN and the factor four it reads four times as many, 131,072. This is how to start it in vLLM, a program that runs language models on a server.

```bash
vllm serve Qwen/Qwen3-8B --max-model-len 131072 --hf-overrides \
  '{"rope_parameters": {"rope_type": "yarn", "factor": 4.0, "rope_theta": 1000000,
    "original_max_position_embeddings": 32768}}'
```

`rope_theta` is the base of RoPE, the number that sets the speed of all the hands, and for Qwen3 it is a million. The page of the model still gives an older command with the parameter `--rope-scaling`. New versions of vLLM no longer accept it.

The authors of Qwen3 advise switching YaRN on only if you really have long texts, because on short ones the model may answer a little worse. In our experiment with Pythia the error at the beginning of the text also grew a little, from 2.49 to 2.70.

## Where the name comes from

YaRN stands for *Yet another RoPE extensioN method*. Bowen Peng, Jeffrey Quesnelle, Honglu Fan and Enrico Shippole described it in 2023. It grew out of a discussion on Reddit, where that summer amateurs were teaching the first LLaMA to read long texts. The word *yarn* means thread, and also a long story.
