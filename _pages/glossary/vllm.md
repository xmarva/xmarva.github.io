---
layout: term
permalink: /glossary/vllm/
term: vllm
title: "vLLM"
aka: "LLM inference server, LLM serving engine"
seo_title: "vLLM, a program that serves a language model to many"
seo_description: "vLLM is a free program that runs a language model on a server and answers many people at once. What makes it fast, how to start it and when to choose another."
answer: "vLLM is a free program that runs a language model on a server and answers many people at the same time. You give it the name of an open model, it loads the model onto a graphics card and accepts requests over the network. Its main merit is that it leaves almost no memory empty and keeps the card busy all the time. So one computer serves several times more people than with a simple program that answers in turn."
draw:
  label: "How many more requests vLLM handled with the same waiting time, compared with earlier systems. Earlier systems 1, vLLM from 2 to 4."
  rows:
    - { name: "earlier systems", width: 25, text: "1×", rest: true }
    - { name: "vLLM, at least", width: 50, text: "2×" }
    - { name: "vLLM, at most", width: 100, text: "4×" }
  note: "How many more requests vLLM handled in 2023 than the best systems of that time, with the same waiting time. The gain depended on the model and on the length of texts, from two to four times."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "What vLLM does with memory and requests, and which settings it has"
sources:
  - "Kwon, W., Li, Z., Zhuang, S., et al. (2023). [Efficient memory management for large language model serving with PagedAttention](https://arxiv.org/abs/2309.06180). SOSP."
  - "[vLLM documentation](https://docs.vllm.ai/)."
near: [paged-attention, continuous-batching, gguf, time-to-first-token]
og_image: https://modelsofmind.com/assets/img/glossary/card-vllm.png
og_image_alt: "vLLM, a program that serves a language model to many"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## What it is needed for

A language model that has been downloaded is only a file with weights, the numbers it learned. To get answers, one needs a program that loads them, accepts a question and writes the text word by word.

For one person a simple one will do. But if a hundred people come at once, a simple program answers them in turn, and the hundredth waits for the ninety-nine others. vLLM writes the answers to all of them together.

## What makes it fast

**It gives out memory in small pages.** For each conversation a model stores a [KV cache](/glossary/kv-cache/), numbers about everything that has been said. They used to be given room for the longest possible conversation, and most of it stood empty. vLLM gives out room piece by piece, as the text grows. This is [PagedAttention](/glossary/paged-attention/), and the program was built around it.

**It doesn’t wait for the slow ones.** When one answer is finished, its place is taken by the next request at once. This is [continuous batching](/glossary/continuous-batching/).

**It doesn’t read the same thing twice.** If many requests begin with one instruction, the numbers for it are calculated once and used for all.

The authors of the program, Woosuk Kwon and colleagues from the University of California, Berkeley, compared it in 2023 with the best systems of the time. With the same waiting time vLLM handled two to four times more requests.

## How to start it

Two commands in a terminal are needed. `pip install vllm` installs the program. `vllm serve Qwen/Qwen3-8B` downloads a model from Hugging Face, a site where models are shared, and starts the server. Qwen3-8B is an open model with 8 billion weights, and it needs a graphics card with about 24 GB of memory.

When the server is running, one can ask it something with this Python program.

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
answer = client.chat.completions.create(
    model="Qwen/Qwen3-8B",
    messages=[{"role": "user", "content": "Why is the sky blue?"}],
)
print(answer.choices[0].message.content)
```

The program asks why the sky is blue and prints the answer. The address *localhost:8000* means that the server works on the same computer. Our own server needs no key, so *none* is written instead of one.

vLLM accepts requests in the same form as OpenAI’s service, that is why the library here is called *openai*. So a program written for that service can be switched to one’s own model by changing the address of the server and the name of the model.

Two settings are used most often. `--max-model-len` limits the length of a conversation. `--gpu-memory-utilization` says what share of the card’s memory may be taken.

## When to choose something else

| Situation | What suits |
|---|---|
| A service for many people, a server with a graphics card | vLLM or SGLang, a similar program |
| One person, a laptop without a powerful card | the programs llama.cpp or Ollama with [GGUF](/glossary/gguf/) files |
| Experiments with a model, a look inside | Transformers, a Python library |

For one person vLLM gives almost no gain, because it wins by serving many at once. It also takes nearly all the memory of the card straight away, so that there is room for conversations. This often surprises people, but it is how it should be, and the share can be reduced with the setting above.
