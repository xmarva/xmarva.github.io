---
layout: term
permalink: /glossary/continuous-batching/
term: continuous-batching
title: "Continuous batching"
aka: "In-flight batching, iteration-level scheduling"
seo_title: "Continuous batching, serving many people with one model"
seo_description: "In continuous batching a new request joins the work as soon as a place is free. Why this multiplies the speed of a server, with a simulation in Python."
answer: "Continuous batching is a way of answering many people with one language model. The model writes several answers at the same time, a word of each per step. As soon as one answer is finished, its place is taken by the next request from the queue. In the older way the whole group waited for its longest answer, and the places of the short ones stood empty. So the same computer now gives out several times more text."
draw:
  label: "Three places and eight steps. In a fixed group two places stand empty after short answers. With continuous batching new answers take these places at once."
  cells:
    - { name: "fixed, 1", cells: ["+A", "+A", "+A", "+A", "+A", "+A", "+A", "+A"] }
    - { name: "fixed, 2", cells: ["+B", "+B", "-", "-", "-", "-", "-", "-"] }
    - { name: "fixed, 3", cells: ["+C", "+C", "+C", "-", "-", "-", "-", "-"] }
    - { name: "continuous, 1", cells: ["+A", "+A", "+A", "+A", "+A", "+A", "+A", "+A"] }
    - { name: "continuous, 2", cells: ["+B", "+B", "+D", "+D", "+D", "+F", "+F", "+F"] }
    - { name: "continuous, 3", cells: ["+C", "+C", "+C", "+E", "+E", "+G", "+G", "+G"] }
  note: "Three places in the memory of a server over eight steps. A letter means that a word of answer A, B and so on is being written there. With a fixed group two places stand empty until answer A is ready. With continuous batching other answers are written there in the meantime."
lessons:
  - url: /blog/2025/inference-optimization/
    why: "How a server fills free places and what it gave in real systems"
  - url: /blog/2026/transformers-from-scratch-08-serving/
    why: "The same idea in a small translation service, with measurements"
sources:
  - "Yu, G.-I., Jeong, J. S., Kim, G.-W., Kim, S., & Chun, B.-G. (2022). [Orca: a distributed serving system for transformer-based generative models](https://www.usenix.org/conference/osdi22/presentation/yu). OSDI."
near: [vllm, paged-attention, time-to-first-token, kv-cache]
og_image: https://modelsofmind.com/assets/img/glossary/card-continuous-batching.png
og_image_alt: "Continuous batching, serving many people with one model"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## Why write several answers at once

For every word it writes, a language model has to read all its weights, the numbers it learned, from the memory of the graphics card. This takes most of the time. If ten answers are written together, the weights are read once for all ten, and the step takes hardly longer. Such a group is called a batch.

The trouble is that answers differ in length. One person asks for a translation of a word, another for a whole essay. If the group is let go only when all the answers are ready, the first person’s place stands empty while the essay is being written. The first person may be waiting too, although the answer has long been finished.

## A simulation

Let us imagine a server with eight places (*seats* in the program) and 200 requests that came at the same moment. An answer has 20, 40, 60 or 400 [tokens](/glossary/token/), that is, words or pieces of words. In one step the server writes one token of each answer.

```python
import random

random.seed(0)
seats = 8                                                    # answers written at the same time
lengths = [random.choice([20, 40, 60, 400]) for _ in range(200)]   # tokens in each answer

def fixed(lengths):                     # a group leaves when its longest answer is ready
    steps, done = 0, []
    for i in range(0, len(lengths), seats):
        group = lengths[i:i + seats]
        done += [steps + n for n in group]
        steps += max(group)
    return steps, done

def continuous(lengths):                # a free seat is taken at the next step
    waiting, at_work, steps, done = list(lengths), [], 0, []
    while waiting or at_work:
        while waiting and len(at_work) < seats:
            at_work.append(waiting.pop(0))
        steps += 1
        at_work = [n - 1 for n in at_work]
        done += [steps for n in at_work if n == 0]
        at_work = [n for n in at_work if n]
    return steps, done

for name, way in (("fixed groups", fixed), ("continuous", continuous)):
    steps, done = way(lengths)
    print(f"{name:13} steps {steps:6,}   seats busy {sum(lengths) / (steps * seats):4.0%}"
          f"   an answer is ready after {sum(done) / len(done):5,.0f} steps on average")
```

<pre class="gl-out gl-told" markdown="0"><code>fixed groups  steps  9,320   seats busy  33%   an answer is ready after 4,434 steps on average
continuous    steps  3,300   seats busy  94%   an answer is ready after 1,463 steps on average</code></pre>

With fixed groups the work took 9,320 steps, and the places were busy only 33% of the time. In almost every group there was an answer with 400 tokens, and the next group couldn’t start until it was ready.

With continuous batching it took 3,300 steps, almost three times fewer, and the places were busy 94% of the time. An answer was ready three times sooner on average. The model and the computer were the same, only the order of work changed.

## What it gave in practice

The method was proposed in 2022 by Gyeong-In Yu and colleagues from Seoul in a system called Orca. On a model the size of GPT-3, with 175 billion weights, it handled 36.9 times more requests than an earlier NVIDIA program at the same waiting time. The gain depends on how much the answers differ in length. If they are all the same and come at once, there is no gain.

Now all the popular servers for language models work like this, for example [vLLM](/glossary/vllm/), SGLang and TensorRT-LLM. One doesn’t have to switch anything on.

## What has to be kept in mind

**Memory.** Each answer keeps its [KV cache](/glossary/kv-cache/) in memory, the numbers the model has stored about its text. The more answers at once, the more memory. When it runs out, new requests wait. This is made easier by [PagedAttention](/glossary/paged-attention/).

**Long questions.** A new request first has to be read, and this stage is called [prefill](/glossary/prefill/). While a long document is being read, the other answers may freeze for a moment. So servers read it in parts.

**Speed for one person.** While there are few answers, a step hardly gets longer. When there are dozens or hundreds of them, each is written noticeably more slowly. If the wait matters more than the number of people, the size of the group is limited in the settings.
