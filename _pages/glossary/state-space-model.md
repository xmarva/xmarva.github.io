---
layout: term
permalink: /glossary/state-space-model/
term: state-space-model
title: "State space model"
aka: "SSM"
seo_title: "State space model, a memory in which the old fades"
seo_description: "What the state of a state space model is, how it fades at several speeds, why such a model trains quickly, and how it led to S4 and Mamba. With code."
answer: "A state space model is a way to describe something that changes over time with a few numbers, its state. At every step a part of the state is kept and the new input is added, so what is old gradually fades. Engineers have used such models since the 1960s, for example to follow a moving aircraft. In language models the state serves as a memory of the text that has been read. The best known language model of this kind is Mamba."
draw:
  label: "What is left of one signal in three memories. In the fast one 0.37 after one step and nothing after ten. In the slow one 0.97 after one step and 0.55 after twenty."
  cells:
    - { name: "steps", cells: ["-1", "-5", "-10", "-20"] }
    - { name: "fast", cells: ["+0.37", "-0.01", "-0.00", "-0.00"] }
    - { name: "medium", cells: ["+0.74", "+0.22", "-0.05", "-0.00"] }
    - { name: "slow", cells: ["+0.97", "+0.86", "+0.74", "+0.55"] }
  note: "What is left of one signal of size 1 after 1, 5, 10 and 20 steps in three memories that fade at different speeds. Filled cells still hold a noticeable part of it."
lessons:
  - url: /blog/2026/transformer-architectures-10-mamba/
    why: "From the equation to a layer of a language model"
  - url: /blog/2026/hybrid-attention/
    why: "Where such layers work next to attention"
sources:
  - "Kalman, R. E. (1960). [A new approach to linear filtering and prediction problems](https://doi.org/10.1115/1.3662552). Journal of Basic Engineering, 82(1), 35–45."
  - "Gu, A., Goel, K., & Ré, C. (2022). [Efficiently modeling long sequences with structured state spaces](https://arxiv.org/abs/2111.00396). ICLR."
  - "Tay, Y., Dehghani, M., Abnar, S., et al. (2021). [Long range arena: a benchmark for efficient transformers](https://arxiv.org/abs/2011.04006). ICLR."
  - "Gu, A., & Dao, T. (2023). [Mamba: linear-time sequence modeling with selective state spaces](https://arxiv.org/abs/2312.00752). arXiv."
near: [mamba, linear-attention, hybrid-attention, transformer]
og_image: https://modelsofmind.com/assets/img/glossary/card-state-space-model.png
og_image_alt: "State space model, a memory in which the old fades"
last_modified_at: 2026-12-29
---

{% include glossary/still.liquid %}

## The state, step by step

$$h_t = a\, h_{t-1} + b\, x_t, \qquad y_t = c\, h_t$$

Here $$x_t$$ is the number that came in at step $$t$$, $$h_t$$ is the state after this step, and $$y_t$$ is the number the model gives out at this step. The number $$a$$ says which part of the state survives one step, $$b$$ says how strongly the input changes it, and $$c$$ says how the state is turned into this output. In a language model these numbers are learned from texts.

A state usually consists of many numbers, and each fades at its own speed. Let us take three such numbers, give them a one and after it only zeros. In the program `keep` is $$a$$, different for each of the three, and $$b$$ is 1.

```python
import math

keep = [math.exp(-rate) for rate in (1.0, 0.3, 0.03)]  # what survives one step
state = [0.0, 0.0, 0.0]
inputs = [1] + [0] * 20  # one signal, then silence

for time, x in enumerate(inputs):
    state = [k * h + x for k, h in zip(keep, state)]
    if time in (0, 1, 5, 10, 20):
        print(f"after {time:2} steps", *(f"{h:.2f}" for h in state))
```

<pre class="gl-out" markdown="0"><code>after  0 steps 1.00 1.00 1.00
after  1 steps 0.37 0.74 0.97
after  5 steps 0.01 0.22 0.86
after 10 steps 0.00 0.05 0.74
after 20 steps 0.00 0.00 0.55</code></pre>

Each line shows what is left of the signal after so many steps, and the three columns are three memories, a fast, a medium and a slow one. At every step the three memories keep 37, 74 and 97% of what they hold. After five steps the first has almost forgotten the signal. After twenty steps the third still holds more than half of it. Together they know both what has just happened and what happened long ago.

## All the steps at once

Going step by step is slow. Neural networks are trained on graphics cards, and these are fast only when they can do many calculations at the same time. In training, when the whole text is known in advance, a state space model can compute all the steps at once.

The state is a sum of all the earlier inputs, each multiplied by a number that depends only on how long ago it came. Mathematicians call such a sum a convolution, and it can be computed for all the steps at once.

```python
import torch

torch.manual_seed(0)
keep = torch.exp(-torch.tensor([1.0, 0.3, 0.03], dtype=torch.float64))
read = torch.tensor([0.5, -0.2, 0.7], dtype=torch.float64)
x = torch.randn(1000, dtype=torch.float64)

# the first way, one step after another
state, one_by_one = torch.zeros(3, dtype=torch.float64), []
for value in x:
    state = keep * state + value
    one_by_one.append(read @ state)

# the second way, all steps at once
# echo: how strongly an input is felt after 0, 1, 2... steps
echo = (keep ** torch.arange(1000).view(-1, 1)) @ read
size = 2000
product = torch.fft.rfft(x, size) * torch.fft.rfft(echo, size)
at_once = torch.fft.irfft(product, size)[:1000]
print(f"largest difference {(torch.stack(one_by_one) - at_once).abs().max():.0e}")
```

<pre class="gl-out" markdown="0"><code>largest difference 4e-15</code></pre>

The program computes a thousand steps in both ways. In `echo` it stores how strongly an input is felt after 0, 1, 2 and more steps. The sum itself is computed with the fast Fourier transform, a standard quick method for convolutions. The two results differ by at most 4e-15, which is 0.000000000000004, the usual rounding error of a computer.

When the model writes a new text, it goes step by step, and there the small state is an advantage, because each step takes little memory and work.

## From aircraft to texts

Rudolf Kálmán made such models popular in 1960, in a paper on how to estimate the state of a changing system from inaccurate measurements.

In 2021 Albert Gu, Karan Goel and Christopher Ré built the neural network S4 on them. It worked with sequences of more than ten thousand steps. S4 also solved a task called Path-X, in which earlier models had failed. A picture is fed to the network pixel by pixel, about 16 thousand in all, and it has to say whether two points in the picture are joined by a line.

In S4 the numbers $$a$$, $$b$$ and $$c$$ are the same for every token of a text, that is, for every word or piece of a word. So the model can’t decide that one word is worth remembering and another isn’t. [Mamba](/glossary/mamba/) solved this in 2023. In it these numbers depend on the token.

## Compared with attention

Attention is the mechanism with which GPT and similar models look through all the words they have read at every step.

| | [Attention](/glossary/self-attention/) | State space model |
|---|---|---|
| Memory for the text read so far | grows with every token | always the same |
| Work for a new token | grows with the text | always the same |
| Finding an exact detail far back | good at it | worse, a part has faded |
| Examples | GPT, Llama | S4, Mamba |

Many new models combine the two and keep a few layers with attention among the layers with a state.
